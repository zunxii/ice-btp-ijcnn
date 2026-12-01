"""End-to-end tests for ICE losses, frozen-VLM gradient propagation, and evaluation suite."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ice.config import ICETrainingConfig
from ice.eval.interventions import (
    run_dose_response_experiment,
    run_interchange_and_specificity_experiment,
    verify_noop_and_gradient,
)
from ice.eval.metrics import summarize_dose_response, summarize_interchange
from ice.models.baselines import DiffMeansBaseline, RandomDirectionBaseline
from ice.models.sae import ClinicalTopKSAE
from ice.training.ice_trainer import train_ice_intervention_aware
from ice.training.losses import interchange_loss, monotonicity_loss, specificity_loss


class _MockFrozenVLM(nn.Module):
    """Differentiable mock VLM probing projector activations for two findings."""

    def __init__(self, hidden_dim: int = 16, n_tokens: int = 4) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.proj = nn.Linear(hidden_dim, 2, bias=False)
        for p in self.parameters():
            p.requires_grad_(False)
        self.h_bank = torch.randn(12, 1, n_tokens, hidden_dim)

    def score_with_intervention(
        self,
        image_idx: int,
        finding: str,
        delta: torch.Tensor | None = None,
        grad: bool = False,
        capture: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        h = self.h_bank[image_idx]
        if capture is not None:
            capture["h"] = h.detach().clone()
        with torch.set_grad_enabled(grad):
            h_mod = h if delta is None else (h + delta)
            pooled = h_mod.mean(dim=1)  # [1, D]
            logits = self.proj(pooled)[0]  # [2]
            c_idx = 0 if finding == "Pleural Effusion" else 1
            return logits[c_idx]


def test_losses_behavior():
    m_inter = torch.tensor(1.5, requires_grad=True)
    l_i = interchange_loss(m_inter, 2.0, huber_delta=1.0)
    assert l_i.item() > 0.0

    l_s = specificity_loss([torch.tensor(0.2)], [0.2], huber_delta=1.0)
    assert l_s.item() == 0.0

    assert monotonicity_loss(torch.tensor(1.0), torch.tensor(2.0), expected_sign=1.0).item() == 0.0
    assert monotonicity_loss(torch.tensor(2.0), torch.tensor(1.0), expected_sign=1.0).item() > 0.0


def test_ice_gradient_flow_through_frozen_vlm_and_eval_suite():
    findings = ["Pleural Effusion", "Cardiomegaly"]
    vlm = _MockFrozenVLM(hidden_dim=16, n_tokens=4)
    H = vlm.h_bank.squeeze(1).clone()  # [12, 4, 16]

    # Create labels aligned with mock VLM logits so matched pairs exist
    with torch.no_grad():
        raw_scores = torch.stack(
            [
                torch.stack([vlm.score_with_intervention(i, f) for f in findings])
                for i in range(12)
            ]
        )
    Y = (raw_scores > raw_scores.median(dim=0).values).float()

    paths = [f"CheXpert/patient{i}/study1/view1_frontal.jpg" for i in range(12)]
    train_idx = np.arange(0, 8)
    val_idx = np.arange(8, 12)

    sae = ClinicalTopKSAE(
        input_dim=16,
        latent_dim=32,
        top_k=8,
        n_concepts=2,
        anchors_per_finding=2,
        anchor_activation="softplus",
    )
    initial_vlm_proj = vlm.proj.weight.clone()
    initial_sae_enc = sae.encoder.weight.clone()

    sanity = verify_noop_and_gradient(
        vlm_probe=vlm,
        image=0,
        finding="Pleural Effusion",
        cached_activation=H[0],
    )
    assert sanity["margin_diff"] == 0.0
    assert sanity["grad_norm"] > 0.0

    cfg = ICETrainingConfig(
        epochs=2,
        lr=1e-2,
        grad_accum_steps=2,
        pairs_per_epoch=4,
        lambda_monotonicity=0.1,
    )
    res = train_ice_intervention_aware(
        sae=sae,
        vlm_probe=vlm,
        activations=H,
        labels=Y,
        paths=paths,
        findings=findings,
        baseline_margins={},
        train_idx=train_idx,
        val_idx=val_idx,
        activation_scale=1.0,
        cfg=cfg,
        image_loader=lambda idx: idx,
        seed=42,
    )
    assert len(res["history"]) == 2
    assert torch.equal(vlm.proj.weight, initial_vlm_proj)
    assert not torch.equal(sae.encoder.weight, initial_sae_enc)

    dose_df = run_dose_response_experiment(
        sae=sae,
        vlm_probe=vlm,
        activations=H,
        labels=Y,
        paths=paths,
        findings=findings,
        eval_idx=val_idx,
        activation_scale=1.0,
        strengths=[0.0, 0.5, 1.0, 2.0],
        max_images_per_finding=2,
        image_loader=lambda idx: idx,
    )
    assert not dose_df.empty
    dose_summary = summarize_dose_response(dose_df)
    assert "Pleural Effusion" in dose_summary

    rand_b = RandomDirectionBaseline.from_seed(n_concepts=2, hidden_dim=16, seed=42)
    diff_b = DiffMeansBaseline.fit(H[train_idx], Y[train_idx])
    inter_df = run_interchange_and_specificity_experiment(
        sae=sae,
        vlm_probe=vlm,
        activations=H,
        labels=Y,
        paths=paths,
        findings=findings,
        eval_idx=val_idx,
        activation_scale=1.0,
        method_name="ICE",
        max_pairs_per_finding=2,
        image_loader=lambda idx: idx,
        random_baseline=rand_b,
        diff_means_baseline=diff_b,
    )
    assert set(inter_df["method"].unique()) == {"ICE", "RandomDirection", "DiffMeans"}
    inter_summary = summarize_interchange(inter_df)
    assert any(k.startswith("ICE::") for k in inter_summary)
