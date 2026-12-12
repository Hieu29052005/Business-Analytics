PYTHON ?= python3

.PHONY: help install all generate clean eda features test

help:
	@echo "Targets:"
	@echo "  make install   Install Python dependencies"
	@echo "  make all       Run Modules 1-4 end-to-end"
	@echo "  make generate  Generate synthetic data + dictionary"
	@echo "  make clean     Clean base + synthetic tables"
	@echo "  make eda       Generate EDA figures and insights"
	@echo "  make features  Build model dataset + pipeline smoke test"
	@echo "  make test      Run pytest"

install:
	$(PYTHON) -m pip install -r requirements.txt

all:
	$(PYTHON) -m src.run_pipeline all

generate:
	$(PYTHON) -m src.run_pipeline generate

clean:
	$(PYTHON) -m src.run_pipeline clean

eda:
	$(PYTHON) -m src.run_pipeline eda

features:
	$(PYTHON) -m src.run_pipeline features

test:
	$(PYTHON) -m pytest -q
