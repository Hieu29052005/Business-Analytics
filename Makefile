PYTHON ?= python3

.PHONY: help install all generate clean eda features train monitor report api app test

help:
	@echo "Targets:"
	@echo "  make install   Install Python dependencies"
	@echo "  make all       Run Modules 1-8 end-to-end"
	@echo "  make generate  Generate synthetic data + dictionary"
	@echo "  make clean     Clean base + synthetic tables"
	@echo "  make eda       Generate EDA figures and insights"
	@echo "  make features  Build model dataset + pipeline smoke test"
	@echo "  make train     Select features, train, segment, write serving bundle"
	@echo "  make monitor   Drift and performance report"
	@echo "  make report    Final PDF report and PPTX slides"
	@echo "  make api       Serve the API on port 8000"
	@echo "  make app       Open the staff app"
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

train:
	$(PYTHON) -m src.run_pipeline train

monitor:
	$(PYTHON) -m src.run_pipeline monitor

report:
	$(PYTHON) -m src.run_pipeline report

api:
	$(PYTHON) -m uvicorn src.api:app --port 8000

app:
	$(PYTHON) -m streamlit run app/streamlit_app.py

test:
	$(PYTHON) -m pytest -q
