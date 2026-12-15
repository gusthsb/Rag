.PHONY: install run debug clean lint lint-strict test

ARGS ?= --help

install:
	uv sync

run:
	uv run python -m src $(ARGS)

debug:
	uv run python -m pdb -m src $(ARGS)

clean:
	find . -maxdepth 4 \( -name "__pycache__" -o -name ".mypy_cache" -o -name ".pytest_cache" -o -name ".ruff_cache" -o -name "*.egg-info" \) -not -path "./data/*" -not -path "./.venv/*" -exec rm -rf {} +
	find src tests -type f \( -name "*.pyc" -o -name "*.pyo" \) -delete 2>/dev/null || true

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run flake8 .
	uv run mypy . --strict

test:
	uv run pytest
