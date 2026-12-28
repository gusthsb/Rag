"""Corpus ingestion, lexical tokenization, and BM25 index persistence."""

from collections import Counter
import json
from pathlib import Path
import re
import sys
from typing import Dict, FrozenSet, List, Tuple

from tqdm import tqdm

from src.chunking import (
    MarkdownTextChunker,
    PythonCodeChunker,
    chunk_document,
    is_supported_corpus_file,
)
from src.models import BM25IndexMetadata, DocumentChunk, IndexedChunkRecord

MAX_ALLOWED_CHUNK_SIZE: int = 2000

METADATA_FILENAME: str = "metadata.json"
CHUNKS_FILENAME: str = "chunks.json"
POSTINGS_FILENAME: str = "postings.json"

STOPWORDS: FrozenSet[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)

_RAW_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_WORD_RE = re.compile(r"([a-z0-9])([A-Z][a-z])")
_CAMEL_ACRONYM_TAIL_RE = re.compile(r"([a-z]{2,}|[0-9])([A-Z])")
_CAMEL_ACRONYM_HEAD_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_BOILERPLATE_PREFIX_RE = re.compile(
    r"^data/raw(?:/vllm-[0-9A-Za-z._-]+)?/"
)


def _normalize_token(token: str) -> str:
    """Apply lightweight plural normalization to a lowercase token.

    Preserves short acronyms (e.g. `v1`, `kv`, `tp`, `os`) and words ending
    in `ss`, `us`, or `is` (e.g. `class`, `status`, `redis`).

    Args:
        token: Lowercase alphanumeric token.

    Returns:
        Normalized root token string.
    """
    if len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if (
        token.endswith("s")
        and not token.endswith(("ss", "us", "is"))
        and not token[-2].isdigit()
    ):
        return token[:-1]
    return token


def _split_identifier(raw_token: str) -> List[str]:
    """Decompose `snake_case` and `CamelCase` identifiers into sub-tokens.

    Retains the full compound identifier alongside its split parts so both
    verbatim code queries (`load_lora_adapter`) and natural-language queries
    (`load LoRA adapter`) match.

    Args:
        raw_token: Raw `[A-Za-z0-9_]+` match from text.

    Returns:
        List of lowercase candidate token strings (prior to stopword filter).
    """
    cleaned = raw_token.strip("_")
    if not cleaned:
        return []

    lowered_full = cleaned.lower()
    parts: List[str] = []

    is_compound = "_" in cleaned or (
        cleaned != lowered_full and cleaned != cleaned.upper()
    )
    if is_compound:
        parts.append(lowered_full)

    for segment in cleaned.split("_"):
        if not segment:
            continue
        spaced = _CAMEL_WORD_RE.sub(r"\1 \2", segment)
        spaced = _CAMEL_ACRONYM_TAIL_RE.sub(r"\1 \2", spaced)
        spaced = _CAMEL_ACRONYM_HEAD_RE.sub(r"\1 \2", spaced)
        sub_parts = spaced.split()
        for sub in sub_parts:
            parts.append(sub.lower())

    if not parts:
        parts.append(lowered_full)

    return parts


def tokenize_text(text: str) -> List[str]:
    """Tokenize code or prose into normalized BM25 search terms.

    Splits `snake_case` and `CamelCase` identifiers, removes English
    stopwords and single-character noise, and normalizes simple plurals.

    Args:
        text: Input code snippet, Markdown section, or search query.

    Returns:
        Ordered list of normalized lexical tokens.
    """
    if not text:
        return []

    tokens: List[str] = []
    for match in _RAW_TOKEN_RE.finditer(text):
        for candidate in _split_identifier(match.group(0)):
            if len(candidate) < 2 or candidate in STOPWORDS:
                continue
            norm = _normalize_token(candidate)
            if len(norm) >= 2 and norm not in STOPWORDS:
                tokens.append(norm)

    return tokens


def _format_corpus_path(path: Path) -> str:
    """Format a discovered file path relative to the project working root.

    Guarantees verbatim POSIX paths such as
    `data/raw/vllm-0.10.1/docs/features/lora.md` even if an absolute
    `corpus_dir` was supplied on the command line.

    Args:
        path: File path discovered inside `corpus_dir`.

    Returns:
        POSIX relative path when inside current working directory, otherwise
        `path.as_posix()`.
    """
    if not path.is_absolute():
        return path.as_posix()
    try:
        cwd = Path.cwd().resolve()
        return path.resolve().relative_to(cwd).as_posix()
    except ValueError:
        return path.as_posix()


class CorpusIndexer:
    """Ingest corpus files, chunk documents, and persist a BM25 index.

    Attributes:
        max_chunk_size: Enforced maximum character length per chunk (<= 2000).
        context_weight: Multiplier applied to structural breadcrumb tokens.
    """

    def __init__(
        self,
        max_chunk_size: int = MAX_ALLOWED_CHUNK_SIZE,
        context_weight: int = 2,
    ) -> None:
        """Initialize the corpus indexer.

        Args:
            max_chunk_size: Target maximum chunk size in characters. Values
                above 2000 are clamped to 2000 to satisfy evaluation limits.
            context_weight: Term-frequency weight for path/symbol breadcrumbs.

        Raises:
            ValueError: If `max_chunk_size <= 0` or `context_weight < 0`.
        """
        if max_chunk_size <= 0:
            raise ValueError("max_chunk_size must be a positive integer.")
        if context_weight < 0:
            raise ValueError("context_weight cannot be negative.")

        if max_chunk_size > MAX_ALLOWED_CHUNK_SIZE:
            print(
                f"Warning: max_chunk_size={max_chunk_size} exceeds maximum "
                f"allowed {MAX_ALLOWED_CHUNK_SIZE}; clamping to "
                f"{MAX_ALLOWED_CHUNK_SIZE}.",
                file=sys.stderr,
            )
            max_chunk_size = MAX_ALLOWED_CHUNK_SIZE

        self.max_chunk_size = max_chunk_size
        self.context_weight = context_weight

    @staticmethod
    def discover_files(corpus_dir: Path) -> List[Path]:
        """Discover all supported code and text files under `corpus_dir`.

        Args:
            corpus_dir: Root directory containing raw corpus files.

        Returns:
            Deterministically sorted list of indexable file paths.

        Raises:
            FileNotFoundError: If `corpus_dir` does not exist.
            NotADirectoryError: If `corpus_dir` is not a directory.
        """
        if not corpus_dir.exists():
            raise FileNotFoundError(
                f"Corpus directory not found: {corpus_dir}"
            )
        if not corpus_dir.is_dir():
            raise NotADirectoryError(
                f"Corpus path is not a directory: {corpus_dir}"
            )

        return sorted(
            path
            for path in corpus_dir.rglob("*")
            if path.is_file() and is_supported_corpus_file(path)
        )

    def _tokenize_chunk(self, chunk: DocumentChunk) -> List[str]:
        """Tokenize a `DocumentChunk` including weighted breadcrumb context.

        Strips the constant `data/raw/vllm-.../` prefix from `context_prefix`
        so shared directory boilerplate does not dilute BM25 document lengths.

        Args:
            chunk: Chunk produced by `PythonCodeChunker` or
                `MarkdownTextChunker`.

        Returns:
            Combined list of lexical tokens for BM25 indexing.
        """
        body_tokens = tokenize_text(chunk.text)
        if self.context_weight == 0 or not chunk.context_prefix:
            return body_tokens

        trimmed_ctx = _BOILERPLATE_PREFIX_RE.sub("", chunk.context_prefix)
        ctx_tokens = tokenize_text(trimmed_ctx)
        if not ctx_tokens:
            return body_tokens

        return (ctx_tokens * self.context_weight) + body_tokens

    def build_and_save(
        self,
        corpus_dir: str = "data/raw",
        index_dir: str = "data/processed",
        show_progress: bool = True,
    ) -> BM25IndexMetadata:
        """Ingest `corpus_dir`, build the BM25 inverted index, and persist it.

        Args:
            corpus_dir: Directory containing raw source files to index.
            index_dir: Destination directory for persisted index JSON files.
            show_progress: Whether to display `tqdm` progress bars.

        Returns:
            `BM25IndexMetadata` summarizing the persisted index.
        """
        corpus_path = Path(corpus_dir)
        out_path = Path(index_dir)
        files = self.discover_files(corpus_path)

        py_chunker = PythonCodeChunker()
        md_chunker = MarkdownTextChunker()
        all_chunks: List[DocumentChunk] = []

        file_iter = tqdm(
            files,
            desc="Chunking",
            unit="file",
            disable=not show_progress,
        )
        for path in file_iter:
            try:
                with path.open("r", encoding="utf-8", errors="replace") as fh:
                    content = fh.read()
            except OSError as exc:
                print(
                    f"Warning: skipping unreadable file {path}: {exc}",
                    file=sys.stderr,
                )
                continue

            rel_path = _format_corpus_path(path)
            doc_chunks = chunk_document(
                file_path=rel_path,
                content=content,
                max_chunk_size=self.max_chunk_size,
                python_chunker=py_chunker,
                markdown_chunker=md_chunker,
            )
            all_chunks.extend(doc_chunks)

        chunk_records: List[Dict[str, object]] = []
        postings: Dict[str, List[Tuple[int, int]]] = {}
        total_tokens = 0

        chunk_iter = tqdm(
            enumerate(all_chunks),
            total=len(all_chunks),
            desc="Tokenizing",
            unit="chunk",
            disable=not show_progress,
        )
        for chunk_id, chunk in chunk_iter:
            tokens = self._tokenize_chunk(chunk)
            doc_len = len(tokens)
            total_tokens += doc_len

            record = IndexedChunkRecord(
                file_path=chunk.file_path,
                first_character_index=chunk.first_character_index,
                last_character_index=chunk.last_character_index,
                doc_len=doc_len,
                chunk_type=chunk.chunk_type,
            )
            chunk_records.append(record.model_dump())

            term_counts = Counter(tokens)
            for term, freq in term_counts.items():
                if term in postings:
                    postings[term].append((chunk_id, freq))
                else:
                    postings[term] = [(chunk_id, freq)]

        num_chunks = len(chunk_records)
        avg_doc_len = (
            float(total_tokens) / float(num_chunks) if num_chunks > 0 else 0.0
        )
        metadata = BM25IndexMetadata(
            num_chunks=num_chunks,
            avg_doc_len=avg_doc_len,
            max_chunk_size=self.max_chunk_size,
            corpus_dir=corpus_path.as_posix(),
        )

        out_path.mkdir(parents=True, exist_ok=True)
        with (out_path / METADATA_FILENAME).open(
            "w", encoding="utf-8"
        ) as meta_fh:
            meta_fh.write(metadata.model_dump_json(indent=2))

        with (out_path / CHUNKS_FILENAME).open(
            "w", encoding="utf-8"
        ) as chunks_fh:
            json.dump(chunk_records, chunks_fh)

        with (out_path / POSTINGS_FILENAME).open(
            "w", encoding="utf-8"
        ) as post_fh:
            json.dump(postings, post_fh)

        return metadata
