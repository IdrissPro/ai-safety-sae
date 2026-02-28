PY ?= python
PIP ?= pip
VENV ?= .venv
CONFIG ?= configs/default_cpu.yaml

.PHONY: help venv install lint format clean \
        download_model build_eval collect_activations train_or_load_sae \
        mine_features label_and_cluster run_interventions evaluate feature_cards \
        run_all

help:
	@echo "Targets:"
	@echo "  venv              Create virtualenv in $(VENV)"
	@echo "  install           Install requirements"
	@echo "  download_model    Download default model artifacts"
	@echo "  build_eval        Build compact eval suite JSONL"
	@echo "  collect_activations  Collect and cache activations"
	@echo "  train_or_load_sae Train or load SAE"
	@echo "  mine_features     Mine top-activating exemplars"
	@echo "  label_and_cluster Auto-label + cluster features"
	@echo "  run_interventions Run suppression/steering sweeps"
	@echo "  evaluate          Compute safety/utility metrics"
	@echo "  feature_cards     Generate per-feature cards"
	@echo "  run_all           End-to-end pipeline"
	@echo ""
	@echo "Variables:"
	@echo "  CONFIG=...         Config file (default $(CONFIG))"
	@echo "  PY=python          Python executable"
	@echo ""
	@echo "Example:"
	@echo "  make run_all CONFIG=configs/default_colab_gpu.yaml"

venv:
	$(PY) -m venv $(VENV)
	@echo "Activate with: source $(VENV)/bin/activate"

install:
	$(PIP) install -U pip
	$(PIP) install -r requirements.txt

download_model:
	$(PY) -m src.cli --config $(CONFIG) download_model

build_eval:
	$(PY) -m src.cli --config $(CONFIG) build_eval_suite

collect_activations:
	$(PY) -m src.cli --config $(CONFIG) collect_activations

train_or_load_sae:
	$(PY) -m src.cli --config $(CONFIG) train_or_load_sae

mine_features:
	$(PY) -m src.cli --config $(CONFIG) mine_features

label_and_cluster:
	$(PY) -m src.cli --config $(CONFIG) label_and_cluster

run_interventions:
	$(PY) -m src.cli --config $(CONFIG) run_interventions

evaluate:
	$(PY) -m src.cli --config $(CONFIG) evaluate

feature_cards:
	$(PY) -m src.cli --config $(CONFIG) make_feature_cards 

run_all:
	$(PY) -m src.cli --config $(CONFIG) run_all

clean:
	rm -rf artifacts/__tmp__
	rm -rf artifacts/runs/*
	rm -rf artifacts/results/*
	rm -rf artifacts/feature_cards/*
	@echo "Kept cached model downloads and activation/sae caches."