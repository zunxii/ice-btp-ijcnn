"""Quantitative evaluation metrics for baseline VLM, SAE quality, and interventions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)

from ice.models.sae import ClinicalTopKSAE, StandardTopKSAE


def evaluate_baseline_predictions(
    df: pd.DataFrame,
    findings: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Compute classification and calibration metrics from MedGemma baseline CSV."""
    results: dict[str, dict[str, Any]] = {}
    for finding in findings:
        sub = df[df["finding"] == finding]
        y_true = sub["ground_truth"].astype(int).to_numpy()
        y_pred = sub["predicted_binary"].astype(int).to_numpy()
        scores = sub["margin"].astype(float).to_numpy()

        auroc = (
            float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) == 2 else float("nan")
        )
        auprc = (
            float(average_precision_score(y_true, scores))
            if len(np.unique(y_true)) == 2
            else float("nan")
        )
        results[finding] = {
            "samples": int(len(sub)),
            "positives": int(y_true.sum()),
            "negatives": int((y_true == 0).sum()),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "auroc": auroc,
            "auprc": auprc,
            "invalid_greedy_tokens": int((~sub["greedy_is_yes_no"].astype(bool)).sum()),
        }
    return results


@torch.no_grad()
def evaluate_sae_representation(
    sae: ClinicalTopKSAE | StandardTopKSAE,
    activations: torch.Tensor,
    labels: torch.Tensor,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    activation_scale: float,
    findings: Sequence[str],
    device: torch.device,
    batch_size: int = 8,
    active_threshold: float = 0.01,
) -> dict[str, Any]:
    """Measure reconstruction R^2, MSE, sparsity, dead feature rate, and concept AUROC."""
    sae.eval()
    sae = sae.to(device)
    train_mean = activations[train_idx].float().mean(dim=(0, 1)).to(device) / activation_scale

    sse = 0.0
    sst = 0.0
    n_elems = 0
    active_counts: list[float] = []
    ever_active = torch.zeros(sae.latent_dim, dtype=torch.bool, device=device)
    preds: list[torch.Tensor] = []
    targs: list[torch.Tensor] = []

    for start in range(0, len(eval_idx), batch_size):
        batch_ids = eval_idx[start : start + batch_size]
        h_norm = activations[batch_ids].to(device).float() / activation_scale
        y = labels[batch_ids]

        if isinstance(sae, ClinicalTopKSAE):
            h_hat, z, logits = sae(h_norm)
            preds.append(logits.sigmoid().cpu())
            targs.append(y.cpu())
        else:
            h_hat, z = sae(h_norm)

        sse += float((h_norm - h_hat).square().sum().item())
        sst += float((h_norm - train_mean).square().sum().item())
        n_elems += h_norm.numel()
        active_counts.append(float((z > active_threshold).sum(dim=-1).float().mean().item()))
        ever_active |= (z > active_threshold).any(dim=(0, 1))

    metrics: dict[str, Any] = {
        "recon_mse_norm": sse / max(1, n_elems),
        "relative_recon_score": 1.0 - sse / max(sst, 1e-12),
        "mean_active_features": float(np.mean(active_counts)),
        "dead_feature_rate": float((~ever_active).float().mean().item()),
    }

    if isinstance(sae, ClinicalTopKSAE):
        p_np = torch.cat(preds).numpy()
        t_np = torch.cat(targs).numpy()
        concept_metrics: dict[str, dict[str, float]] = {}
        for i, finding in enumerate(findings):
            y_i = t_np[:, i]
            p_i = p_np[:, i]
            auroc = float(roc_auc_score(y_i, p_i)) if len(np.unique(y_i)) == 2 else float("nan")
            auprc = (
                float(average_precision_score(y_i, p_i))
                if len(np.unique(y_i)) == 2
                else float("nan")
            )
            concept_metrics[finding] = {
                "auroc": auroc,
                "auprc": auprc,
                "positive_mean_prob": float(p_i[y_i >= 0.5].mean()) if (y_i >= 0.5).any() else float("nan"),
                "negative_mean_prob": float(p_i[y_i < 0.5].mean()) if (y_i < 0.5).any() else float("nan"),
            }
        metrics["concepts"] = concept_metrics
        eval_h = activations[eval_idx].to(device).float() / activation_scale
        metrics["anchor_diagnostics"] = [
            vars(s) for s in sae.anchor_diagnostics(eval_h, active_threshold=active_threshold)
        ]

    return metrics


def summarize_dose_response(dose_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize monotonic dose-response curves per clinical finding."""
    summary: dict[str, Any] = {}
    for finding, grp in dose_df.groupby("finding"):
        corrs: list[float] = []
        strict_mono = 0
        total_imgs = 0
        for _, img_df in grp.groupby("image_idx"):
            ordered = img_df.sort_values("strength")
            if len(ordered) >= 3:
                rho, _ = spearmanr(ordered["strength"], ordered["margin_change"])
                if not np.isnan(rho):
                    corrs.append(float(rho))
                diffs = np.diff(ordered["margin_change"].to_numpy())
                if np.all(diffs >= -1e-6) and np.any(diffs > 1e-6):
                    strict_mono += 1
                total_imgs += 1

        by_strength = {
            str(k): float(v)
            for k, v in grp.groupby("strength")["margin_change"].mean().items()
        }
        summary[str(finding)] = {
            "n_images": int(grp["image_idx"].nunique()),
            "mean_margin_change_by_strength": by_strength,
            "mean_spearman_rho": float(np.mean(corrs)) if corrs else float("nan"),
            "monotonic_fraction": float(strict_mono / total_imgs) if total_imgs else float("nan"),
        }
    return summary


def summarize_interchange(interchange_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize interchange faithfulness, perturbation norm, and cross-disease specificity."""
    summary: dict[str, Any] = {}
    for (method, finding), grp in interchange_df.groupby(["method", "target_finding"]):
        key = f"{method}::{finding}"
        target_shift = grp["signed_target_shift"].to_numpy()
        gap_reduction = grp["gap_reduction_fraction"].to_numpy()
        off_target_abs = grp["mean_abs_offtarget_shift"].to_numpy()
        delta_norm = grp["delta_l2_norm"].to_numpy()

        mean_abs_target = float(np.mean(np.abs(grp["target_margin_change"].to_numpy())))
        mean_abs_off = float(np.mean(off_target_abs)) if len(off_target_abs) else 0.0
        spec_ratio = mean_abs_target / max(mean_abs_off, 1e-6)

        summary[key] = {
            "method": str(method),
            "target_finding": str(finding),
            "n_pairs": int(len(grp)),
            "directional_success_rate": float(np.mean(target_shift > 0.0)),
            "mean_signed_target_shift": float(np.mean(target_shift)),
            "mean_gap_reduction_fraction": float(np.mean(gap_reduction)),
            "mean_abs_target_shift": mean_abs_target,
            "mean_abs_offtarget_shift": mean_abs_off,
            "specificity_ratio": float(spec_ratio),
            "mean_delta_l2_norm": float(np.mean(delta_norm)),
            "normalized_target_effect": float(
                mean_abs_target / max(float(np.mean(delta_norm)), 1e-6)
            ),
        }
    return summary
