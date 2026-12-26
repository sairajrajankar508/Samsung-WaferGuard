PY ?= python
W = $(PY) -m waferguard.cli

.PHONY: all data features train experiments index eval perf serve test lint

all: data features train index eval serve

data:
	$(W) data
features:
	$(W) features
train:
	$(W) train
experiments:
	$(W) experiments
index:
	$(W) index
eval:
	$(W) eval
perf:
	$(W) perf
serve:
	$(W) serve
test:
	$(PY) -m pytest --cov=waferguard --cov-report=term-missing
lint:
	ruff check .
	ruff format --check waferguard tests
	mypy waferguard
