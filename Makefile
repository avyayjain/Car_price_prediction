.PHONY: help setup install install-dev test test-cov lint format format-check pre-commit app clean

PYTHON ?= .venv-cardekho/Scripts/python.exe
UV ?= uv

help:
	@echo "Available targets:"
	@echo "  setup        - Create Python 3.10.17 virtual environment (.venv-cardekho) using uv"
	@echo "  install      - Install runtime dependencies and editable cardekho package"
	@echo "  install-dev  - Install runtime + dev dependencies and editable cardekho package"
	@echo "  test         - Run pytest test suite"
	@echo "  test-cov     - Run pytest with coverage report"
	@echo "  lint         - Run Ruff linter"
	@echo "  format       - Format code with Ruff"
	@echo "  format-check - Check code formatting without modifying files"
	@echo "  pre-commit   - Run pre-commit hooks on all files"
	@echo "  app          - Launch Streamlit application (available from Phase 09)"
	@echo "  clean        - Remove cache and temporary artifacts"

setup:
	$(UV) venv .venv-cardekho --python 3.10.17

install:
	$(UV) pip install --python $(PYTHON) -r requirements.txt
	$(UV) pip install --python $(PYTHON) --no-deps -e .

install-dev:
	$(UV) pip install --python $(PYTHON) -r requirements-dev.txt
	$(UV) pip install --python $(PYTHON) --no-deps -e .

test:
	$(PYTHON) -m pytest

test-cov:
	$(PYTHON) -m pytest --cov=cardekho --cov-report=term-missing

lint:
	$(PYTHON) -m ruff check src tests

format:
	$(PYTHON) -m ruff format src tests

format-check:
	$(PYTHON) -m ruff format --check src tests

pre-commit:
	$(PYTHON) -m pre_commit run --all-files

app:
	$(PYTHON) -m streamlit run app/streamlit_app.py

clean:
	rm -rf .pytest_cache .ruff_cache htmlcov .coverage
	find . -type d -name "__pycache__" -exec rm -rf {} +
