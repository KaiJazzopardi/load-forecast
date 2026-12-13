PYTHON ?= python

.PHONY: lint test validate gate ci kg-version train register registry-show registry-alias

lint:
	$(PYTHON) -m ruff check src tests

test:
	$(PYTHON) -m pytest -q

validate:
	$(PYTHON) -m load_forecast.validate

gate:
	$(PYTHON) -m load_forecast.holdout --gate

ci: lint test validate kg-version gate

kg-version:
	$(PYTHON) -m load_forecast.calendar_kb

train:
	$(PYTHON) -m load_forecast.train $(if $(TRAIN_START),--train-start $(TRAIN_START),)

register:
	$(PYTHON) -m load_forecast.registry register

registry-show:
	$(PYTHON) -m load_forecast.registry show

registry-alias:
	$(PYTHON) -m load_forecast.registry alias $(ALIAS) $(VERSION)
