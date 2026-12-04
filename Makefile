.PHONY: setup test lint format typecheck check run help

help:
	@echo "Available commands:"
	@echo "  make setup     - Install package and dev dependencies"
	@echo "  make test      - Run unit tests with pytest and coverage"
	@echo "  make lint      - Check code style and formatting with ruff"
	@echo "  make format    - Format code with ruff"
	@echo "  make typecheck - Run strict static type checking with mypy"
	@echo "  make check     - Run lint, typecheck, and test"
	@echo "  make run       - Launch the Streamlit dashboard"

setup:
	pip install -e ".[dev]"

test:
	pytest --cov=src tests/

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .

typecheck:
	mypy src/ app.py streamlit_app.py tests/

check: lint typecheck test

run:
	streamlit run streamlit_app.py
