"""Command-line interface definitions built with Python Fire."""

import sys

from src.indexer import CorpusIndexer


class RagCLI:
    """Expose indexing, retrieval, answer generation, and evaluation CLIs."""

    def index(
        self,
        max_chunk_size: int = 2000,
        corpus_dir: str = "data/raw",
        index_dir: str = "data/processed",
    ) -> None:
        """Ingest corpus files and build the persisted lexical index.

        Args:
            max_chunk_size: Maximum character width per indexed chunk.
            corpus_dir: Directory containing raw source files.
            index_dir: Directory where processed index files are saved.
        """
        try:
            chunk_limit = int(max_chunk_size)
            indexer = CorpusIndexer(max_chunk_size=chunk_limit)
            meta = indexer.build_and_save(
                corpus_dir=str(corpus_dir),
                index_dir=str(index_dir),
                show_progress=True,
            )
            clean_dir = str(index_dir).rstrip("/")
            print(
                f"Ingestion complete! Indexed {meta.num_chunks} chunks "
                f"under {clean_dir}/"
            )
        except (ValueError, TypeError, OSError) as exc:
            print(f"Indexing error: {exc}", file=sys.stderr)

    def search(
        self,
        query: str = "",
        k: int = 5,
        index_dir: str = "data/processed",
    ) -> None:
        """Retrieve top-k source spans for a single query.

        Args:
            query: Natural-language or code question to search.
            k: Number of top snippets to return.
            index_dir: Directory containing the persisted index.
        """
        print(
            f"[search] Ready to implement (query={query!r}, k={k}, "
            f"index_dir={index_dir})."
        )

    def search_dataset(
        self,
        dataset_path: str = "",
        k: int = 10,
        save_directory: str = "data/output/search_results",
        index_dir: str = "data/processed",
    ) -> None:
        """Run retrieval over a JSON dataset and write StudentSearchResults.

        Args:
            dataset_path: Path to input RagDataset JSON file.
            k: Number of top snippets to retrieve per question.
            save_directory: Directory where output JSON will be written.
            index_dir: Directory containing the persisted index.
        """
        print(
            f"[search_dataset] Ready to implement "
            f"(dataset_path={dataset_path}, k={k}, "
            f"save_directory={save_directory})."
        )

    def answer(
        self,
        query: str = "",
        k: int = 5,
        index_dir: str = "data/processed",
        model_name: str = "Qwen/Qwen3-0.6B",
    ) -> None:
        """Retrieve context and generate an answer for a single query.

        Args:
            query: Question to answer.
            k: Number of snippets to retrieve.
            index_dir: Directory containing the persisted index.
            model_name: Hugging Face model identifier.
        """
        print(
            f"[answer] Ready to implement (query={query!r}, k={k}, "
            f"model_name={model_name})."
        )

    def answer_dataset(
        self,
        student_search_results_path: str = "",
        save_directory: str = "data/output/search_results_and_answer",
        model_name: str = "Qwen/Qwen3-0.6B",
    ) -> None:
        """Generate grounded answers for a StudentSearchResults JSON file.

        Args:
            student_search_results_path: Path to StudentSearchResults JSON.
            save_directory: Directory where output JSON will be saved.
            model_name: Hugging Face model identifier.
        """
        print(
            f"[answer_dataset] Ready to implement "
            f"(path={student_search_results_path}, "
            f"save_directory={save_directory}, model_name={model_name})."
        )

    def evaluate(
        self,
        student_search_results_path: str = "",
        dataset_path: str = "",
    ) -> None:
        """Compute local recall@k metrics against a ground-truth dataset.

        Args:
            student_search_results_path: Path to StudentSearchResults JSON.
            dataset_path: Path to ground-truth AnsweredQuestions JSON.
        """
        print(
            f"[evaluate] Ready to implement "
            f"(results={student_search_results_path}, "
            f"dataset={dataset_path})."
        )


def main() -> None:
    """Run the Python Fire CLI with top-level exception handling."""
    try:
        import fire

        fire.Fire(RagCLI)
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
