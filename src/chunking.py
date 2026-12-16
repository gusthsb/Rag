"""Document chunking strategies for Python code and Markdown/text."""

import ast
from pathlib import Path
import re
from typing import List, Sequence, Set, Tuple

from src.models import DocumentChunk

PYTHON_EXTENSIONS: Set[str] = {".py", ".pyi"}
TEXT_EXTENSIONS: Set[str] = {
    ".md",
    ".mdx",
    ".rst",
    ".txt",
    ".yaml",
    ".yml",
    ".toml",
    ".cmake",
    ".cfg",
    ".ini",
    ".sh",
    ".jinja",
    ".cu",
    ".cuh",
    ".cpp",
    ".c",
    ".h",
    ".hpp",
}
SPECIAL_TEXT_FILENAMES: Set[str] = {
    "CMakeLists.txt",
    "Dockerfile",
    "Makefile",
    "MANIFEST.in",
}

_ATX_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_FALLBACK_PY_DEF_RE = re.compile(
    r"^(?:async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)"
)


def _compute_line_offsets(content: str) -> List[int]:
    """Compute 0-based starting character index for each line plus EOF.

    Args:
        content: Full file content string.

    Returns:
        List of length `num_lines + 1` mapping 0-based line indices to
        character offsets, with `len(content)` as the final sentinel.
    """
    offsets: List[int] = [0]
    cursor = 0
    for line in content.splitlines(keepends=True):
        cursor += len(line)
        offsets.append(cursor)
    return offsets


def _trim_whitespace_span(
    content: str,
    start: int,
    end: int,
) -> Tuple[int, int]:
    """Trim leading and trailing blank lines while preserving exact offsets.

    Args:
        content: Original file content.
        start: Raw start character offset.
        end: Raw end character offset.

    Returns:
        Adjusted `(new_start, new_end)` character span. If the span contains
        only whitespace, returns `(start, start)`.
    """
    if start >= end:
        return start, start

    sub = content[start:end]
    if not sub.strip():
        return start, start

    # Trim leading empty lines (keep indentation on the first non-empty line)
    pos = 0
    while pos < len(sub):
        nl = sub.find("\n", pos)
        if nl == -1:
            break
        if sub[pos:nl].strip():
            break
        pos = nl + 1

    # Trim trailing whitespace/newlines
    rpos = len(sub)
    while rpos > pos and sub[rpos - 1] in " \t\r\n":
        rpos -= 1

    if pos >= rpos:
        return start, start
    return start + pos, start + rpos


def _find_split_point(
    content: str,
    window_start: int,
    max_end: int,
) -> int:
    """Find the cleanest split boundary within `(window_start, max_end]`.

    Prefers double-newline boundaries, then single-newline boundaries, then
    whitespace, falling back to `max_end` when a single token fills the span.

    Args:
        content: Full file content.
        window_start: Starting character index of the current slice.
        max_end: Maximum allowed ending character index.

    Returns:
        Selected end character index strictly greater than `window_start`
        and at most `max_end`.
    """
    span_len = max_end - window_start
    min_split = window_start + max(1, span_len // 2)
    window = content[window_start:max_end]
    rel_min = min_split - window_start

    dbl_nl = window.rfind("\n\n", rel_min)
    if dbl_nl != -1:
        return window_start + dbl_nl

    sgl_nl = window.rfind("\n", rel_min)
    if sgl_nl != -1:
        return window_start + sgl_nl + 1

    # Try any newline even in the first half before cutting mid-line
    any_nl = window.rfind("\n", 1)
    if any_nl != -1 and any_nl >= max(1, span_len // 4):
        return window_start + any_nl + 1

    space_idx = window.rfind(" ", rel_min)
    if space_idx != -1:
        return window_start + space_idx + 1

    return max_end


def _split_oversized_span(
    content: str,
    start: int,
    end: int,
    max_chunk_size: int,
    overlap: int,
) -> List[Tuple[int, int]]:
    """Split `[start, end)` into sub-spans of width at most `max_chunk_size`.

    Args:
        content: Original file content.
        start: Starting character index.
        end: Ending character index.
        max_chunk_size: Maximum character length per sub-span.
        overlap: Desired character overlap between consecutive sub-spans.

    Returns:
        List of `(sub_start, sub_end)` tuples guaranteed to satisfy
        `0 < sub_end - sub_start <= max_chunk_size`.
    """
    t_start, t_end = _trim_whitespace_span(content, start, end)
    if t_start >= t_end:
        return []
    if t_end - t_start <= max_chunk_size:
        return [(t_start, t_end)]

    safe_overlap = max(0, min(overlap, max_chunk_size // 3))
    spans: List[Tuple[int, int]] = []
    cursor = t_start

    while cursor < t_end:
        remaining = t_end - cursor
        if remaining <= max_chunk_size:
            c_start, c_end = _trim_whitespace_span(content, cursor, t_end)
            if c_start < c_end:
                spans.append((c_start, c_end))
            break

        limit = cursor + max_chunk_size
        cut = _find_split_point(content, cursor, limit)
        if cut <= cursor or cut > limit:
            cut = limit

        c_start, c_end = _trim_whitespace_span(content, cursor, cut)
        if c_start < c_end:
            spans.append((c_start, c_end))

        if safe_overlap == 0 or cut >= t_end:
            next_cursor = cut
        else:
            raw_back = max(cursor + 1, cut - safe_overlap)
            nl_after = content.find("\n", raw_back, cut)
            if nl_after != -1 and nl_after + 1 < cut:
                next_cursor = nl_after + 1
            else:
                next_cursor = cut

        if next_cursor <= cursor:
            next_cursor = cut
        cursor = next_cursor

    return spans


def _build_chunks_from_spans(
    file_path: str,
    content: str,
    raw_items: Sequence[Tuple[int, int, str]],
    max_chunk_size: int,
    overlap: int,
    chunk_type: str,
) -> List[DocumentChunk]:
    """Convert raw `(start, end, context_prefix)` items into validated chunks.

    Args:
        file_path: Exact relative corpus path.
        content: Full file content string.
        raw_items: Sequence of `(start, end, context_prefix)` spans.
        max_chunk_size: Maximum character length per chunk.
        overlap: Character overlap when splitting oversized spans.
        chunk_type: Strategy tag (`"python"` or `"markdown"`).

    Returns:
        List of `DocumentChunk` objects with exact character indices.
    """
    chunks: List[DocumentChunk] = []
    seen: Set[Tuple[int, int]] = set()

    for start, end, ctx in raw_items:
        for s_idx, e_idx in _split_oversized_span(
            content, start, end, max_chunk_size, overlap
        ):
            if (s_idx, e_idx) in seen:
                continue
            text = content[s_idx:e_idx]
            if not text.strip():
                continue
            seen.add((s_idx, e_idx))
            chunks.append(
                DocumentChunk(
                    file_path=file_path,
                    first_character_index=s_idx,
                    last_character_index=e_idx,
                    text=text,
                    context_prefix=ctx,
                    chunk_type=chunk_type,
                )
            )

    return chunks


class PythonCodeChunker:
    """AST-aware chunking strategy tailored to Python source files.

    Attributes:
        overlap: Character overlap used when splitting oversized code blocks.
    """

    def __init__(self, overlap: int = 180) -> None:
        """Initialize the Python code chunker.

        Args:
            overlap: Character overlap used when splitting long functions.
        """
        self.overlap = overlap

    @staticmethod
    def _node_line_bounds(node: ast.AST) -> Tuple[int, int]:
        """Return 1-based inclusive `(start_line, end_line)` for an AST node.

        Includes leading decorators for classes and functions.

        Args:
            node: Parsed Python AST statement node.

        Returns:
            Tuple `(start_lineno, end_lineno)`.
        """
        start_line = getattr(node, "lineno", 1)
        decorators = getattr(node, "decorator_list", [])
        for dec in decorators:
            dec_line = getattr(dec, "lineno", start_line)
            if dec_line < start_line:
                start_line = dec_line
        end_line = getattr(node, "end_lineno", None) or start_line
        return start_line, end_line

    def _collect_class_spans(
        self,
        cls_node: ast.ClassDef,
        line_offsets: Sequence[int],
        max_chunk_size: int,
        parent_ctx: str,
    ) -> List[Tuple[int, int, str]]:
        """Extract semantic spans from a Python class definition.

        Keeps small classes intact; decomposes larger classes into class
        header/attributes plus individual methods tagged with class context.

        Args:
            cls_node: `ast.ClassDef` node to segment.
            line_offsets: Precomputed line-to-character offset table.
            max_chunk_size: Maximum character size per chunk.
            parent_ctx: Enclosing scope breadcrumb string.

        Returns:
            List of `(start_char, end_char, context_prefix)` tuples.
        """
        start_line, end_line = self._node_line_bounds(cls_node)
        cls_start = line_offsets[start_line - 1]
        cls_end = line_offsets[min(end_line, len(line_offsets) - 1)]
        cls_ctx = f"{parent_ctx} | class {cls_node.name}".strip(" |")

        if cls_end - cls_start <= max_chunk_size:
            return [(cls_start, cls_end, cls_ctx)]

        spans: List[Tuple[int, int, str]] = []
        cursor = cls_start

        for child in cls_node.body:
            if isinstance(
                child,
                (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
            ):
                c_start_line, c_end_line = self._node_line_bounds(child)
                c_start = line_offsets[c_start_line - 1]
                c_end = line_offsets[min(c_end_line, len(line_offsets) - 1)]

                if c_start > cursor:
                    spans.append((cursor, c_start, cls_ctx))

                if isinstance(child, ast.ClassDef):
                    spans.extend(
                        self._collect_class_spans(
                            child, line_offsets, max_chunk_size, cls_ctx
                        )
                    )
                else:
                    method_ctx = f"{cls_ctx} def {child.name}"
                    spans.append((c_start, c_end, method_ctx))

                cursor = max(cursor, c_end)

        if cursor < cls_end:
            spans.append((cursor, cls_end, cls_ctx))

        return spans

    def _chunk_via_ast(
        self,
        file_path: str,
        content: str,
        tree: ast.Module,
        max_chunk_size: int,
    ) -> List[Tuple[int, int, str]]:
        """Build raw AST-aligned spans across a parsed Python module.

        Args:
            file_path: Exact corpus path used as base context.
            content: Full Python source code.
            tree: Parsed `ast.Module` root.
            max_chunk_size: Maximum character width per chunk.

        Returns:
            List of `(start_char, end_char, context_prefix)` spans.
        """
        line_offsets = _compute_line_offsets(content)
        base_ctx = file_path
        spans: List[Tuple[int, int, str]] = []
        cursor = 0

        for node in tree.body:
            if isinstance(
                node,
                (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
            ):
                s_line, e_line = self._node_line_bounds(node)
                n_start = line_offsets[s_line - 1]
                n_end = line_offsets[min(e_line, len(line_offsets) - 1)]

                if n_start > cursor:
                    spans.append((cursor, n_start, base_ctx))

                if isinstance(node, ast.ClassDef):
                    spans.extend(
                        self._collect_class_spans(
                            node, line_offsets, max_chunk_size, base_ctx
                        )
                    )
                else:
                    fn_ctx = f"{base_ctx} | def {node.name}"
                    spans.append((n_start, n_end, fn_ctx))

                cursor = max(cursor, n_end)

        if cursor < len(content):
            spans.append((cursor, len(content), base_ctx))

        return spans

    def _chunk_fallback_lines(
        self,
        file_path: str,
        content: str,
    ) -> List[Tuple[int, int, str]]:
        """Fallback line-based splitter when `ast.parse` hits `SyntaxError`.

        Splits at top-level `class` and `def` declarations without crashing.

        Args:
            file_path: Exact corpus file path.
            content: Raw Python-like source string.

        Returns:
            List of `(start_char, end_char, context_prefix)` spans.
        """
        spans: List[Tuple[int, int, str]] = []
        lines = content.splitlines(keepends=True)
        seg_start = 0
        cursor = 0
        current_ctx = file_path

        for line in lines:
            match = _FALLBACK_PY_DEF_RE.match(line)
            if match and cursor > seg_start:
                spans.append((seg_start, cursor, current_ctx))
                seg_start = cursor
                current_ctx = f"{file_path} | {match.group(1)}"
            elif match:
                current_ctx = f"{file_path} | {match.group(1)}"
            cursor += len(line)

        if seg_start < len(content):
            spans.append((seg_start, len(content), current_ctx))

        return spans

    def chunk(
        self,
        file_path: str,
        content: str,
        max_chunk_size: int = 2000,
    ) -> List[DocumentChunk]:
        """Chunk a Python source file into AST-aligned `DocumentChunk` items.

        Args:
            file_path: Verbatim corpus-relative file path.
            content: Full text content of the Python file.
            max_chunk_size: Maximum character span length (must be > 0).

        Returns:
            Ordered list of `DocumentChunk` instances.

        Raises:
            ValueError: If `max_chunk_size <= 0`.
        """
        if max_chunk_size <= 0:
            raise ValueError("max_chunk_size must be a positive integer.")
        if not content or not content.strip():
            return []

        try:
            tree = ast.parse(content)
            raw_spans = self._chunk_via_ast(
                file_path, content, tree, max_chunk_size
            )
        except SyntaxError:
            raw_spans = self._chunk_fallback_lines(file_path, content)

        return _build_chunks_from_spans(
            file_path=file_path,
            content=content,
            raw_items=raw_spans,
            max_chunk_size=max_chunk_size,
            overlap=self.overlap,
            chunk_type="python",
        )


class MarkdownTextChunker:
    """Heading-hierarchy and block-aware chunker for Markdown and text.

    Attributes:
        overlap: Character overlap used when splitting oversized text blocks.
    """

    def __init__(self, overlap: int = 120) -> None:
        """Initialize the Markdown and plain-text chunker.

        Args:
            overlap: Character overlap used when splitting oversized blocks.
        """
        self.overlap = overlap

    @staticmethod
    def _extract_sections(
        file_path: str,
        content: str,
    ) -> List[Tuple[int, int, str]]:
        """Segment Markdown/text along ATX headings outside fenced code blocks.

        Args:
            file_path: Verbatim corpus-relative file path.
            content: Full text content of the document.

        Returns:
            List of `(section_start, section_end, breadcrumb_context)` tuples.
        """
        lines = content.splitlines(keepends=True)
        if not lines:
            return []

        sections: List[Tuple[int, int, str]] = []
        heading_stack: List[Tuple[int, str]] = []
        in_fence = False
        fence_marker = ""

        sec_start = 0
        sec_ctx = file_path
        cursor = 0

        for line in lines:
            fence_match = _FENCE_RE.match(line)
            if fence_match:
                token = fence_match.group(1)
                if not in_fence:
                    in_fence = True
                    fence_marker = token[0] * len(token)
                elif (
                    token[0] == fence_marker[0]
                    and len(token) >= len(fence_marker)
                ):
                    in_fence = False
                    fence_marker = ""
            elif not in_fence:
                heading_match = _ATX_HEADING_RE.match(line)
                if heading_match:
                    if cursor > sec_start:
                        sections.append((sec_start, cursor, sec_ctx))

                    level = len(heading_match.group(1))
                    title = heading_match.group(2).strip()
                    while heading_stack and heading_stack[-1][0] >= level:
                        heading_stack.pop()
                    heading_stack.append((level, title))

                    trail = " > ".join(h_title for _, h_title in heading_stack)
                    sec_ctx = f"{file_path} | {trail}" if trail else file_path
                    sec_start = cursor

            cursor += len(line)

        if sec_start < len(content):
            sections.append((sec_start, len(content), sec_ctx))

        return sections

    @staticmethod
    def _split_section_into_blocks(
        content: str,
        sec_start: int,
        sec_end: int,
    ) -> List[Tuple[int, int]]:
        """Split a long section into atomic paragraph or fenced-code blocks.

        Args:
            content: Full file content.
            sec_start: Section start character offset.
            sec_end: Section end character offset.

        Returns:
            List of `(block_start, block_end)` spans covering `[sec_start,
            sec_end)`.
        """
        sub = content[sec_start:sec_end]
        lines = sub.splitlines(keepends=True)
        blocks: List[Tuple[int, int]] = []

        in_fence = False
        fence_marker = ""
        blk_start = sec_start
        cursor = sec_start

        for line in lines:
            fence_match = _FENCE_RE.match(line)
            if fence_match:
                token = fence_match.group(1)
                if not in_fence:
                    in_fence = True
                    fence_marker = token[0] * len(token)
                elif (
                    token[0] == fence_marker[0]
                    and len(token) >= len(fence_marker)
                ):
                    in_fence = False
                    fence_marker = ""

            next_cursor = cursor + len(line)
            if not in_fence and not line.strip():
                if next_cursor > blk_start:
                    blocks.append((blk_start, next_cursor))
                    blk_start = next_cursor
            cursor = next_cursor

        if blk_start < sec_end:
            blocks.append((blk_start, sec_end))

        return blocks

    def _pack_section_blocks(
        self,
        content: str,
        sec_start: int,
        sec_end: int,
        sec_ctx: str,
        max_chunk_size: int,
    ) -> List[Tuple[int, int, str]]:
        """Pack paragraph/code blocks of a section within `max_chunk_size`.

        Args:
            content: Full file content.
            sec_start: Section start character offset.
            sec_end: Section end character offset.
            sec_ctx: Breadcrumb context prefix for this section.
            max_chunk_size: Maximum character length per chunk.

        Returns:
            List of `(start_char, end_char, sec_ctx)` packed spans.
        """
        t_start, t_end = _trim_whitespace_span(content, sec_start, sec_end)
        if t_start >= t_end:
            return []
        if t_end - t_start <= max_chunk_size:
            return [(t_start, t_end, sec_ctx)]

        blocks = self._split_section_into_blocks(content, t_start, t_end)
        packed: List[Tuple[int, int, str]] = []
        cur_start: int = -1
        cur_end: int = -1

        for b_start, b_end in blocks:
            if not content[b_start:b_end].strip():
                continue
            if cur_start == -1:
                cur_start, cur_end = b_start, b_end
                continue

            if b_end - cur_start <= max_chunk_size:
                cur_end = b_end
            else:
                packed.append((cur_start, cur_end, sec_ctx))
                cur_start, cur_end = b_start, b_end

        if cur_start != -1 and cur_end > cur_start:
            packed.append((cur_start, cur_end, sec_ctx))

        return packed

    def chunk(
        self,
        file_path: str,
        content: str,
        max_chunk_size: int = 2000,
    ) -> List[DocumentChunk]:
        """Chunk a Markdown or plain-text document into `DocumentChunk` items.

        Args:
            file_path: Verbatim corpus-relative file path.
            content: Full text content of the document.
            max_chunk_size: Maximum character span length (must be > 0).

        Returns:
            Ordered list of `DocumentChunk` instances.

        Raises:
            ValueError: If `max_chunk_size <= 0`.
        """
        if max_chunk_size <= 0:
            raise ValueError("max_chunk_size must be a positive integer.")
        if not content or not content.strip():
            return []

        sections = self._extract_sections(file_path, content)
        packed_spans: List[Tuple[int, int, str]] = []
        for s_start, s_end, s_ctx in sections:
            packed_spans.extend(
                self._pack_section_blocks(
                    content, s_start, s_end, s_ctx, max_chunk_size
                )
            )

        return _build_chunks_from_spans(
            file_path=file_path,
            content=content,
            raw_items=packed_spans,
            max_chunk_size=max_chunk_size,
            overlap=self.overlap,
            chunk_type="markdown",
        )


def is_supported_corpus_file(path: Path) -> bool:
    """Determine whether a corpus file should be ingested and chunked.

    Excludes hidden directories (e.g. `.git`, `.github`, `.buildkite`),
    `__pycache__`, binary assets, and noisy machine-generated JSON configs.

    Args:
        path: Candidate file path inside the raw corpus directory.

    Returns:
        `True` if the file is an indexable Python or Markdown/text source.
    """
    for part in path.parts:
        if part == "__pycache__":
            return False
        if part.startswith(".") and part not in {".", ".."}:
            return False

    suffix = path.suffix.lower()
    if suffix in PYTHON_EXTENSIONS or suffix in TEXT_EXTENSIONS:
        return True
    return path.name in SPECIAL_TEXT_FILENAMES


def chunk_document(
    file_path: str,
    content: str,
    max_chunk_size: int = 2000,
    python_chunker: PythonCodeChunker | None = None,
    markdown_chunker: MarkdownTextChunker | None = None,
) -> List[DocumentChunk]:
    """Route a document to the Python or Markdown/text chunking strategy.

    Args:
        file_path: Verbatim corpus-relative file path.
        content: Full file text content.
        max_chunk_size: Maximum character span width per chunk.
        python_chunker: Optional reusable `PythonCodeChunker` instance.
        markdown_chunker: Optional reusable `MarkdownTextChunker` instance.

    Returns:
        List of `DocumentChunk` objects produced by the appropriate strategy.
    """
    suffix = Path(file_path).suffix.lower()
    if suffix in PYTHON_EXTENSIONS:
        chunker_py = python_chunker or PythonCodeChunker()
        return chunker_py.chunk(file_path, content, max_chunk_size)

    chunker_md = markdown_chunker or MarkdownTextChunker()
    return chunker_md.chunk(file_path, content, max_chunk_size)
