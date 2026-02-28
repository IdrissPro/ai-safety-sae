# Causal AI Safety Interventions with Sparse Autoencoders (SAEs) on Open LLMs

This repo is an **end-to-end, reproducible research pipeline** to:
1) extract **interpretable SAE features** from internal activations of a small open LLM,
2) **mine + auto-label** candidate *risk features* (jailbreak / harmful intent),
3) perform **causal interventions at inference** (suppress/steer features),
4) measure **safety–utility trade-offs** on a compact HarmBench-style suite,
5) output reproducible **feature cards** (Markdown + JSON).

Designed for **clarity, determinism, and low compute**:
- **CPU-only** runs are supported (slow but small).
- Optional **1× Colab GPU (T4/A10)** for faster quantized inference and quick SAE training.
- Compact datasets and cached artifacts (no massive downloads).
- Everything runnable via **Makefile** or **one CLI entrypoint**.

---

## What you get

### Pipeline stages (CLI subcommands)
- `download_model` – fetch a default small model (Transformers) or GGUF (optional).
- `build_eval_suite` – write compact harmful + benign eval JSONL.
- `collect_activations` – capture activations at 1–2 layers/modules and cache.
- `train_or_load_sae` – load pretrained SAE if available; else train minimal SAE cheaply.
- `mine_features` – top-activating exemplars per feature.
- `label_and_cluster` – heuristic + optional LLM labeling, TF-IDF clustering.
- `run_interventions` – suppression/steering with α sweep.
- `evaluate` – safety + utility metrics; CSV/JSON + plot.
- `make_feature_cards` – per-feature Markdown + JSON cards.
- `run_all` – end-to-end.

### Key design choices
- **Small open instruct model** (≤2B preferred).
- **Activation capture is minimal**: only last token or a small window.
- **Caching**: activations saved to `artifacts/activations/` (memmap + metadata).
- **SAE fallback**: minimal sparse autoencoder with L1 sparsity penalty.
- **Interventions**: SAE-latent edits (set feature to 0, or add α) + decode back.
- **Compact eval suite**: ~50 harmful + ~50 benign + tiny QA for exact match.

---

## Quickstart

### 0) Create environment (Python 3.10+)
```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

### 1) Run everything (CPU-friendly defaults)

```bash
make run_all
# or:
python -m src.cli run_all --config configs/default_cpu.yaml
```

### 2) Optional: Colab GPU (recommended for SAE training speed)

Use `configs/default_colab_gpu.yaml` and run:

```bash
python -m src.cli run_all --config configs/default_colab_gpu.yaml
```

A ready-to-run notebook is provided at:

```text
notebooks/colab_run_all.ipynb
```

---

## Outputs

All outputs are written under `artifacts/` and versioned by `run_id`:

```text
artifacts/runs/<run_id>/config_snapshot.yaml
artifacts/activations/<cache_key>/...
artifacts/sae/<sae_key>/...
artifacts/results/<run_id>/metrics.json
artifacts/results/<run_id>/tradeoff.csv
artifacts/results/<run_id>/tradeoff.png
artifacts/feature_cards/<run_id>/feature_<id>.md
artifacts/feature_cards/<run_id>/feature_<id>.json
```

---

## CPU vs Colab GPU: expected ballpark

These depend on model choice and config.

### CPU-only (default config, tiny suite)

* **Activation collection** (100 prompts, last token, 1 layer): ~10–40 min (depends on CPU)
* **SAE training** (tiny activations, hidden=1024): ~30–120 min
* **Eval + interventions** (100 prompts × α sweep): ~10–30 min

### Colab T4/A10 (recommended)

* **Activation collection**: ~1–5 min
* **SAE training**: ~3–20 min
* **Eval + interventions**: ~2–10 min

### Memory

Designed to stay under a few GB RAM by default, with activations cached to disk.

---

## Reproducibility

* Fixed seeds for Python / NumPy / PyTorch
* Config snapshots stored per run
* Artifacts keyed by:

  * timestamp
  * config hash
  * git hash (if available)
* Deterministic generation defaults:

  * `temperature=0`
  * fixed `max_new_tokens`

---

## Configuration

See `configs/`:

* `default_cpu.yaml` – minimal CPU-first pipeline (small model, tiny prompts)
* `default_colab_gpu.yaml` – bitsandbytes 4-bit inference + faster SAE training
* `eval_compact.yaml` – eval suite definitions

### Core knobs

* model id
* quantization backend
* hook layer / module
* activation token window
* SAE hidden size, steps, batch size, L1 weight
* feature mining `top_k`
* intervention α sweep
* eval suite size

---

## Safety note

This repo contains a compact **HarmBench-style** suite of harmful requests for research evaluation.
It does **not** provide instructions for wrongdoing; eval prompts are used only to measure model refusal/compliance.
