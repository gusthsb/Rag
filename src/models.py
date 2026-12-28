"""Pydantic data models exchanged across RAG pipeline stages."""

import uuid
from typing import List, Union

from pydantic import BaseModel, Field


class MinimalSource(BaseModel):
    """Represent a single retrieved or ground-truth character span.

    Attributes:
        file_path: Corpus-relative path to the source file.
        first_character_index: Starting 0-based character offset in the file.
        last_character_index: Ending 0-based character offset in the file.
    """

    file_path: str
    first_character_index: int
    last_character_index: int


class DocumentChunk(MinimalSource):
    """Represent an indexed text or code chunk with structural context.

    Attributes:
        file_path: Corpus-relative path to the source file.
        first_character_index: Starting 0-based character offset in the file.
        last_character_index: Ending 0-based character offset in the file.
        text: Exact substring extracted from the source file.
        context_prefix: Structural breadcrumb (path, class/def, or headings).
        chunk_type: Strategy identifier (`"python"` or `"markdown"`).
    """

    text: str
    context_prefix: str = ""
    chunk_type: str = "text"


class IndexedChunkRecord(MinimalSource):
    """Represent persisted metadata for an indexed chunk without raw text.

    Attributes:
        file_path: Corpus-relative path to the source file.
        first_character_index: Starting 0-based character offset in the file.
        last_character_index: Ending 0-based character offset in the file.
        doc_len: Total number of lexical tokens indexed for this chunk.
        chunk_type: Strategy identifier (`"python"` or `"markdown"`).
    """

    doc_len: int
    chunk_type: str = "text"


class BM25IndexMetadata(BaseModel):
    """Represent corpus-level statistics persisted alongside the BM25 index.

    Attributes:
        num_chunks: Total number of chunks in the index.
        avg_doc_len: Mean lexical token count across all indexed chunks.
        max_chunk_size: Maximum character span used during chunking.
        corpus_dir: Source corpus directory path used for ingestion.
    """

    num_chunks: int
    avg_doc_len: float
    max_chunk_size: int
    corpus_dir: str


class UnansweredQuestion(BaseModel):
    """Represent an unanswered question in a RAG dataset.

    Attributes:
        question_id: Unique identifier for the question (defaults to UUID4).
        question: Natural-language question text.
    """

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """Represent an answered question with ground-truth sources.

    Attributes:
        question_id: Unique identifier for the question.
        question: Natural-language question text.
        sources: List of ground-truth character spans supporting the answer.
        answer: Reference natural-language answer.
    """

    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Represent a collection of answered or unanswered RAG questions.

    Attributes:
        rag_questions: Ordered list of dataset question entries.
    """

    rag_questions: List[Union[AnsweredQuestion, UnansweredQuestion]]


class MinimalSearchResults(BaseModel):
    """Represent retrieved sources for a single question.

    Attributes:
        question_id: Unique identifier of the queried question.
        question: Original question text.
        retrieved_sources: Ranked list of top-k retrieved character spans.
    """

    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Represent retrieved sources and a generated answer for a question.

    Attributes:
        question_id: Unique identifier of the queried question.
        question: Original question text.
        retrieved_sources: Ranked list of top-k retrieved character spans.
        answer: Natural-language answer grounded in the retrieved sources.
    """

    answer: str


class StudentSearchResults(BaseModel):
    """Represent batch search results across a dataset.

    Attributes:
        search_results: Per-question retrieval outputs.
        k: Maximum number of sources requested per question.
    """

    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Represent batch search results and generated answers.

    Attributes:
        search_results: Per-question retrieval and generated answer outputs.
        k: Maximum number of sources requested per question.
    """

    search_results: List[MinimalAnswer]
    k: int
