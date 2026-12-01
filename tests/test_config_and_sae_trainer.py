"""Tests for YAML config loading, Stage 1 SAE trainers, and representation metrics."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ice.config import SAETrainingConfig, load_config
from ice.eval.metrics import evaluate_sae_representation
from ice.models.sae import ClinicalTopKSAE, StandardTopKSAE
from ice.training.sae_trainer import train_clinical_sae, train_standard_sae


def test_pilot_and_full_configs_load_cleanly():
    pilot = load_config("configs/pilot.yaml")
    assert pilot.sae.n_anchors == len(pilot.data.findings) * pilot.sae.anchors_per_finding
    assert pilot.data.csv_name == "valid.csv"

    full = load_config("configs/full_ijcnn.yaml")
    assert full.sae.n_anchors == len(full.data.findings) * full.sae.anchors_per_finding
    assert full.ice_training.lambda_monotonicity > 0.0


def test_config_rejects_mismatched_anchor_count(tmp_path):
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text(
        "data:\n  findings: [A, B]\nsae:\n  n_anchors: 5\n  anchors_per_finding: 4\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="n_anchors"):
        load_config(bad_cfg)


def test_stage1_clinical_and_standard_sae_trainers():
    torch.manual_seed(0)
    H = torch.randn(16, 4, 16)
    Y = torch.tensor([[i % 2, (i // 2) % 2] for i in range(16)], dtype=torch.float32)
    train_idx = np.arange(0, 10)
    val_idx = np.arange(10, 13)
    test_idx = np.arange(13, 16)
    findings = ["Pleural Effusion", "Cardiomegaly"]

    cfg = SAETrainingConfig(batch_size=4, epochs=3, lr=1e-2, revive_dead_anchors=True)
    device = torch.device("cpu")

    c_sae = ClinicalTopKSAE(
        input_dim=16, latent_dim=32, top_k=8, n_concepts=2, anchors_per_finding=2
    )
    c_res = train_clinical_sae(c_sae, H, Y, train_idx, val_idx, cfg, device)
    assert len(c_res["history"]) == 3

    c_eval = evaluate_sae_representation(
        c_sae, H, Y, train_idx, test_idx, c_res["activation_scale"], findings, device
    )
    assert "relative_recon_score" in c_eval
    assert "concepts" in c_eval

    s_sae = StandardTopKSAE(input_dim=16, latent_dim=32, top_k=8)
    s_res = train_standard_sae(s_sae, H, train_idx, val_idx, cfg, device)
    assert len(s_res["history"]) == 3
    s_eval = evaluate_sae_representation(
        s_sae, H, Y, train_idx, test_idx, s_res["activation_scale"], findings, device
    )
    assert "relative_recon_score" in s_eval
