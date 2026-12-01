# Project ICE — Interventional Clinical Explanations

Intervention-aware sparse representation learning for faithful mechanistic interpretability of frozen medical Vision-Language Models (MedGemma 1.5 4B on CheXpert).

## Directory Structure

```text
├── configs/
│   ├── pilot.yaml             # Reproduces & completes the Phase-1 pilot (202 frontal CheXpert valid images)
│   └── full_ijcnn.yaml        # Full multi-finding CheXpert setup for IJCNN experiments
├── scripts/
│   ├── setup_assets.py        # Verifies/downloads CheXpert and MedGemma 1.5 4B
│   ├── run_baseline.py        # Zero-shot MedGemma Yes/No logit-margin baseline
│   ├── extract_activations.py # Extracts & caches projector activations + patient-level splits
│   ├── train_sae.py           # Stage 1: ClinicalTopKSAE (+ optional StandardTopKSAE baseline)
│   ├── train_ice.py           # Stage 2: Intervention-aware ICE training through frozen MedGemma
│   ├── evaluate_interventions.py # No-op/grad checks, dose-response, interchange, specificity, controls
│   └── run_pipeline.py        # End-to-end pipeline orchestrator
├── src/ice/
│   ├── config.py              # Typed YAML config & .env loader
│   ├── data/chexpert.py       # CheXpert loader, uncertainty policy, patient-level splits, matched pairs
│   ├── models/                # MedGemmaProbe, ClinicalTopKSAE, StandardTopKSAE, steering baselines
│   ├── training/              # Loss functions, SAE trainer, ICE intervention trainer
│   ├── eval/                  # Metrics & intervention evaluation suite
│   └── utils/                 # Deterministic seeding, run manifests, logging
└── tests/
    ├── test_data_chexpert.py
    ├── test_sae.py
    ├── test_losses_and_interventions.py
    └── ice-phase1-medgemma-pilot.ipynb  # Original Kaggle Phase-1 pilot notebook
```

## Quick Start

1. **Activate environment and install package in editable mode:**
   ```bash
   .venv/bin/pip install -e .
   ```
2. **Configure credentials (copy `.env.example` to `.env`):**
   - `HF_TOKEN`: Hugging Face access token with accepted terms for `google/medgemma-1.5-4b-it` (needed once to download weights into `models/medgemma-1.5-4b-it/`).
   - CheXpert downloads directly from Hugging Face (`danjacobellis/chexpert`) into `data/chexpert/` — **no Kaggle connection required**.
3. **Run unit tests (CPU-only, no model/dataset download required):**
   ```bash
   .venv/bin/pytest
   ```
4. **Download & materialize dataset + model locally (standalone offline setup):**
   ```bash
   .venv/bin/python scripts/setup_assets.py --config configs/pilot.yaml
   ```
   For the full IJCNN training split (`~11 GB`, 23 shards), pass `--config configs/full_ijcnn.yaml` (or `--max-train-shards N` to start with a subset).
5. **Run the complete reproducible Pilot Pipeline:**
   ```bash
   .venv/bin/python scripts/run_pipeline.py --config configs/pilot.yaml --also-standard-sae
   ```
6. **Run the Full IJCNN Configuration:**
   ```bash
   .venv/bin/python scripts/run_pipeline.py --config configs/full_ijcnn.yaml --also-standard-sae
   ```
