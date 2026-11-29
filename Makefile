PYTHON ?= python

.PHONY: lint test validate gate ci

lint:
	$(PYTHON) -m ruff check src tests

test:
	$(PYTHON) -m pytest -q

validate:
	$(PYTHON) -m load_forecast.validate

gate:
	$(PYTHON) -m load_forecast.holdout --gate

ci: lint test validate gate
