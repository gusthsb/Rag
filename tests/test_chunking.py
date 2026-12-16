"""Unit tests for Python and Markdown/text chunking strategies."""

from pathlib import Path
from typing import Sequence

import pytest

from src.chunking import (
    MarkdownTextChunker,
    PythonCodeChunker,
    chunk_document,
    is_supported_corpus_file,
)
from src.models import DocumentChunk


def _assert_valid_chunks(
    chunks: Sequence[DocumentChunk],
    content: str,
    file_path: str,
    max_chunk_size: int,
) -> None:
    """Assert character span invariants on every generated chunk."""
    for chunk in chunks:
        assert chunk.file_path == file_path
        start = chunk.first_character_index
        end = chunk.last_character_index
        assert 0 <= start < end <= len(content)
        assert end - start <= max_chunk_size
        assert chunk.text == content[start:end]
        assert chunk.text.strip() != ""


def test_python_chunker_decomposes_large_class_with_decorators() -> None:
    """Verify AST chunker splits large classes by method and keeps context."""
    body_a = "\n".join(f"        val_{i} = {i}" for i in range(25))
    body_b = "\n".join(f"        out_{i} = {i} * 2" for i in range(25))
    source = (
        '"""Module docstring."""\n\n'
        "DEFAULT_LIMIT = 42\n\n"
        "class EngineWorker:\n"
        '    """Worker class docstring."""\n\n'
        "    @property\n"
        "    def activation_formats(self) -> tuple[str, str]:\n"
        f"{body_a}\n"
        '        return ("fp8", "bf16")\n\n'
        "    async def execute_model(self) -> int:\n"
        f"{body_b}\n"
        "        return DEFAULT_LIMIT\n"
    )
    path = "data/raw/vllm-0.10.1/vllm/worker.py"
    chunker = PythonCodeChunker()
    chunks = chunker.chunk(path, source, max_chunk_size=600)

    assert len(chunks) >= 3
    _assert_valid_chunks(chunks, source, path, max_chunk_size=600)
    assert all(c.chunk_type == "python" for c in chunks)
    assert any(
        "class EngineWorker def activation_formats" in c.context_prefix
        and "@property" in c.text
        for c in chunks
    )
    assert any(
        "class EngineWorker def execute_model" in c.context_prefix
        for c in chunks
    )


def test_python_chunker_handles_syntax_error_gracefully() -> None:
    """Verify malformed Python code falls back cleanly without crashing."""
    broken = (
        "def broken_func(a, b:\n"
        "    return a + b\n\n"
        "class IncompleteClass\n"
        "    x = 1\n" * 40
    )
    path = "data/raw/vllm-0.10.1/vllm/broken.py"
    chunks = PythonCodeChunker().chunk(path, broken, max_chunk_size=250)

    assert len(chunks) >= 2
    _assert_valid_chunks(chunks, broken, path, max_chunk_size=250)


def test_markdown_chunker_respects_fenced_blocks_and_headings() -> None:
    """Verify `#` inside code fences do not split Markdown headings."""
    doc = (
        "# LoRA Adapters\n\n"
        "Introductory paragraph about LoRA support.\n\n"
        "## Install vLLM\n\n"
        "```shell\n"
        "# This comment inside a fence is NOT a heading\n"
        'pip install "vllm>=0.9.2"\n'
        "```\n\n"
        "### Using API Endpoints\n\n"
        "Send a POST request to `/v1/load_lora_adapter`.\n"
    )
    path = "data/raw/vllm-0.10.1/docs/features/lora.md"
    chunks = MarkdownTextChunker().chunk(path, doc, max_chunk_size=2000)

    assert len(chunks) == 3
    _assert_valid_chunks(chunks, doc, path, max_chunk_size=2000)
    assert "# This comment inside a fence" in chunks[1].text
    assert 'pip install "vllm>=0.9.2"' in chunks[1].text
    assert (
        "LoRA Adapters > Install vLLM > Using API Endpoints"
        in chunks[2].context_prefix
    )


def test_oversized_unbroken_line_never_exceeds_max_chunk_size() -> None:
    """Verify hard-cut fallback handles a single token longer than limit."""
    giant_line = "A" * 2500
    path = "data/raw/vllm-0.10.1/docs/giant.txt"
    chunks = chunk_document(path, giant_line, max_chunk_size=500)

    assert len(chunks) >= 5
    _assert_valid_chunks(chunks, giant_line, path, max_chunk_size=500)


def test_empty_whitespace_and_invalid_max_chunk_size() -> None:
    """Verify degenerate inputs and invalid `max_chunk_size` behavior."""
    assert chunk_document("a.py", "", max_chunk_size=2000) == []
    assert chunk_document("b.md", "   \n\n\t  ", max_chunk_size=2000) == []

    with pytest.raises(ValueError):
        PythonCodeChunker().chunk("a.py", "x = 1", max_chunk_size=0)
    with pytest.raises(ValueError):
        MarkdownTextChunker().chunk("b.md", "# Hi", max_chunk_size=-5)


def test_routing_and_file_filter() -> None:
    """Verify strategy routing and corpus file inclusion filter."""
    py_chunks = chunk_document("vllm/app.py", "def run():\n    return 1\n")
    txt_chunks = chunk_document("CMakeLists.txt", "project(vllm LANGUAGES C)")

    assert py_chunks[0].chunk_type == "python"
    assert txt_chunks[0].chunk_type == "markdown"

    assert is_supported_corpus_file(Path("data/raw/vllm-0.10.1/vllm/llm.py"))
    assert is_supported_corpus_file(
        Path("data/raw/vllm-0.10.1/CMakeLists.txt")
    )
    assert not is_supported_corpus_file(
        Path("data/raw/vllm-0.10.1/.github/workflows/ci.yml")
    )
    assert not is_supported_corpus_file(
        Path("data/raw/vllm-0.10.1/docs/assets/logo.png")
    )
    assert not is_supported_corpus_file(
        Path("data/raw/vllm-0.10.1/vllm/config.json")
    )
