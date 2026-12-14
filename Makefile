.PHONY: test lint tables clean

PYTHON ?= python3

test:
	@if $(PYTHON) -c "import pytest" >/dev/null 2>&1; then \
		PYTHONPATH=src $(PYTHON) -m pytest tests/; \
	else \
		for f in tests/test_*.py; do PYTHONPATH=src $(PYTHON) "$$f" || exit 1; done; \
	fi

lint:
	$(PYTHON) -m ruff check src/ tests/ scripts/

tables:
	PYTHONPATH=src $(PYTHON) scripts/make_tables.py

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache build dist src/*.egg-info
