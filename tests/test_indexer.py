"""Unit tests for lexical tokenization and BM25 index persistence."""

import json
from pathlib import Path

import pytest

from src.indexer import (
    CHUNKS_FILENAME,
    MAX_ALLOWED_CHUNK_SIZE,
    METADATA_FILENAME,
    POSTINGS_FILENAME,
    CorpusIndexer,
    tokenize_text,
)
from src.models import BM25IndexMetadata, IndexedChunkRecord


def test_tokenize_text_splits_identifiers_and_filters_stopwords() -> None:
    """Verify snake_case, CamelCase, stopword removal, and short acronyms."""
    query = (
        "How to use load_lora_adapter with FusedMoEActivationFormats "
        "in v1 KV libraries?"
    )
    tokens = tokenize_text(query)

    assert "how" not in tokens
    assert "to" not in tokens
    assert "with" not in tokens
    assert "in" not in tokens

    assert "load_lora_adapter" in tokens
    assert "load" in tokens
    assert "lora" in tokens
    assert "adapter" in tokens
    assert "fused" in tokens
    assert "moe" in tokens
    assert "activation" in tokens
    assert "format" in tokens
    assert "v1" in tokens
    assert "kv" in tokens
    assert "library" in tokens


def test_tokenize_preserves_words_ending_in_ss_us_is() -> None:
    """Verify plural stemmer does not corrupt words like class or status."""
    tokens = tokenize_text("class status redis adapters")
    assert "class" in tokens
    assert "status" in tokens
    assert "redis" in tokens
    assert "adapter" in tokens


def test_indexer_clamps_chunk_size_and_persists_index(
    tmp_path: Path,
) -> None:
    """Verify end-to-end indexing writes valid metadata, chunks, and terms."""
    corpus_dir = tmp_path / "raw"
    index_dir = tmp_path / "processed"
    corpus_dir.mkdir(parents=True)

    (corpus_dir / "worker.py").write_text(
        "class LoRAWorker:\n"
        "    def load_lora_adapter(self) -> bool:\n"
        "        return True\n",
        encoding="utf-8",
    )
    (corpus_dir / "guide.md").write_text(
        "# Deployment\n\n## Helm Values\n\nConfigure autoscaling replicas.\n",
        encoding="utf-8",
    )
    (corpus_dir / "ignored.json").write_text(
        '{"noise": 123}', encoding="utf-8"
    )

    indexer = CorpusIndexer(max_chunk_size=5000)
    assert indexer.max_chunk_size == MAX_ALLOWED_CHUNK_SIZE

    meta = indexer.build_and_save(
        corpus_dir=str(corpus_dir),
        index_dir=str(index_dir),
        show_progress=False,
    )

    assert meta.num_chunks == 3
    assert meta.avg_doc_len > 0.0

    loaded_meta = BM25IndexMetadata.model_validate_json(
        (index_dir / METADATA_FILENAME).read_text(encoding="utf-8")
    )
    assert loaded_meta.num_chunks == 3

    raw_chunks = json.loads(
        (index_dir / CHUNKS_FILENAME).read_text(encoding="utf-8")
    )
    records = [IndexedChunkRecord.model_validate(item) for item in raw_chunks]
    assert len(records) == 3
    assert all(
        0 < (r.last_character_index - r.first_character_index) <= 2000
        for r in records
    )

    postings = json.loads(
        (index_dir / POSTINGS_FILENAME).read_text(encoding="utf-8")
    )
    assert "lora" in postings
    assert "helm" in postings
    assert "noise" not in postings


def test_indexer_rejects_invalid_args_and_missing_dir(
    tmp_path: Path,
) -> None:
    """Verify invalid max_chunk_size and missing corpus directory errors."""
    with pytest.raises(ValueError):
        CorpusIndexer(max_chunk_size=0)
    with pytest.raises(ValueError):
        CorpusIndexer(max_chunk_size=-100)

    indexer = CorpusIndexer(max_chunk_size=1000)
    with pytest.raises(FileNotFoundError):
        indexer.build_and_save(
            corpus_dir=str(tmp_path / "nonexistent"),
            index_dir=str(tmp_path / "out"),
            show_progress=False,
        )
