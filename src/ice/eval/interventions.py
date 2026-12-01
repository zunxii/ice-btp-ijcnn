"""Interventional verification suite: no-op, gradient check, dose-response, interchange, specificity."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from ice.data.chexpert import InterchangePair, build_matched_pairs, load_chexpert_image
from ice.models.baselines import DiffMeansBaseline, RandomDirectionBaseline
from ice.models.sae import ClinicalTopKSAE


def verify_noop_and_gradient(
    vlm_probe: Any,
    image: Any,
    finding: str,
    cached_activation: torch.Tensor | None = None,
    margin_tol: float = 0.25,
) -> dict[str, Any]:
    """Verify zero-delta intervention preserves margin and gradients flow through frozen VLM."""
    captured: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        orig = float(vlm_probe.score_with_intervention(image, finding, delta=None, grad=False).item())
        zero_shape = (
            (1, *cached_activation.shape)
            if cached_activation is not None and cached_activation.ndim == 2
            else (1, 256, 2560)
        )
        zero_delta = torch.zeros(zero_shape, dtype=torch.float32)
        noop = float(
            vlm_probe.score_with_intervention(
                image, finding, delta=zero_delta, grad=False, capture=captured
            ).item()
        )

    margin_diff = abs(orig - noop)
    if margin_diff > margin_tol:
        raise AssertionError(f"No-op check failed for {finding}: |{orig} - {noop}| = {margin_diff}")

    cached_max_err = float("nan")
    if cached_activation is not None and "h" in captured:
        ref = cached_activation.unsqueeze(0) if cached_activation.ndim == 2 else cached_activation
        cached_max_err = float((captured["h"].float() - ref.float()).abs().max().item())

    probe = torch.zeros_like(captured["h"], dtype=torch.float32, requires_grad=True)
    margin = vlm_probe.score_with_intervention(image, finding, delta=probe, grad=True)
    grad = torch.autograd.grad(margin, probe)[0]
    grad_norm = float(grad.norm().item())
    is_finite = bool(torch.isfinite(grad).all().item())
    if not is_finite or grad_norm <= 0.0:
        raise AssertionError(
            f"Gradient check failed for {finding}: finite={is_finite}, norm={grad_norm}"
        )

    return {
        "finding": finding,
        "original_margin": orig,
        "noop_margin": noop,
        "margin_diff": margin_diff,
        "cached_max_err": cached_max_err,
        "grad_norm": grad_norm,
        "grad_finite": is_finite,
    }


@torch.no_grad()
def run_dose_response_experiment(
    sae: ClinicalTopKSAE,
    vlm_probe: Any,
    activations: torch.Tensor,
    labels: torch.Tensor,
    paths: Sequence[str],
    findings: Sequence[str],
    eval_idx: np.ndarray,
    activation_scale: float,
    strengths: Sequence[float],
    max_images_per_finding: int = 10,
    data_root: Path | None = None,
    image_loader: Callable[[int], Any] | None = None,
    baseline_margins: dict[tuple[str, str], float] | None = None,
) -> pd.DataFrame:
    """Evaluate anchor ablation (alpha=0) and amplification (alpha>1) dose-response curves."""
    sae.eval()
    device = next(sae.parameters()).device
    records: list[dict[str, Any]] = []

    def _get_image(idx: int) -> Any:
        if image_loader is not None:
            return image_loader(idx)
        if data_root is None:
            raise ValueError("Either data_root or image_loader must be provided.")
        return load_chexpert_image(data_root, paths[idx])

    for c, finding in enumerate(findings):
        positives = [int(i) for i in eval_idx if labels[i, c].item() >= 0.5]
        for idx in positives[:max_images_per_finding]:
            img = _get_image(idx)
            try:
                key = (paths[idx], finding)
                if baseline_margins is not None and key in baseline_margins:
                    base_margin = float(baseline_margins[key])
                else:
                    base_margin = float(
                        vlm_probe.score_with_intervention(img, finding, delta=None, grad=False).item()
                    )

                h_norm = activations[idx : idx + 1].to(device).float() / activation_scale
                for strength in strengths:
                    if np.isclose(strength, 1.0):
                        margin = base_margin
                        delta_norm = 0.0
                    else:
                        delta = sae.compute_anchor_scale_delta(
                            h_norm=h_norm,
                            concept_idx=c,
                            strength=float(strength),
                            activation_scale=activation_scale,
                        )
                        delta_norm = float(delta.norm().item())
                        margin = float(
                            vlm_probe.score_with_intervention(
                                img, finding, delta=delta, grad=False
                            ).item()
                        )
                    records.append(
                        {
                            "finding": finding,
                            "concept_idx": c,
                            "image_idx": idx,
                            "strength": float(strength),
                            "base_margin": base_margin,
                            "margin": margin,
                            "margin_change": margin - base_margin,
                            "delta_l2_norm": delta_norm,
                        }
                    )
            finally:
                if hasattr(img, "close"):
                    img.close()

    return pd.DataFrame(records)


@torch.no_grad()
def run_interchange_and_specificity_experiment(
    sae: ClinicalTopKSAE,
    vlm_probe: Any,
    activations: torch.Tensor,
    labels: torch.Tensor,
    paths: Sequence[str],
    findings: Sequence[str],
    eval_idx: np.ndarray,
    activation_scale: float,
    method_name: str = "ICE",
    max_pairs_per_finding: int = 20,
    data_root: Path | None = None,
    metadata_df: pd.DataFrame | None = None,
    image_loader: Callable[[int], Any] | None = None,
    baseline_margins: dict[tuple[str, str], float] | None = None,
    random_baseline: RandomDirectionBaseline | None = None,
    diff_means_baseline: DiffMeansBaseline | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Evaluate latent interchange effectiveness and cross-disease specificity vs controls."""
    sae.eval()
    device = next(sae.parameters()).device
    labels_np = labels.cpu().numpy()
    records: list[dict[str, Any]] = []

    def _get_image(idx: int) -> Any:
        if image_loader is not None:
            return image_loader(idx)
        if data_root is None:
            raise ValueError("Either data_root or image_loader must be provided.")
        return load_chexpert_image(data_root, paths[idx])

    margin_cache: dict[tuple[int, int], float] = {}

    def _base_margin(img: Any, idx: int, c_idx: int) -> float:
        if (idx, c_idx) in margin_cache:
            return margin_cache[(idx, c_idx)]
        key = (paths[idx], findings[c_idx])
        if baseline_margins is not None and key in baseline_margins:
            val = float(baseline_margins[key])
        else:
            val = float(
                vlm_probe.score_with_intervention(
                    img, findings[c_idx], delta=None, grad=False
                ).item()
            )
        margin_cache[(idx, c_idx)] = val
        return val

    for c, finding in enumerate(findings):
        pairs: list[InterchangePair] = build_matched_pairs(
            labels=labels_np,
            indices=eval_idx,
            concept_idx=c,
            metadata_df=metadata_df,
            match_unrelated=True,
            match_view=True,
            bidirectional=True,
            max_pairs=max_pairs_per_finding,
            seed=seed + c,
        )
        other_concepts = [j for j in range(len(findings)) if j != c]

        for pair in pairs:
            src_img = _get_image(pair.source_idx)
            tgt_img = _get_image(pair.target_idx)
            try:
                m_src = _base_margin(src_img, pair.source_idx, c)
                m_tgt = _base_margin(tgt_img, pair.target_idx, c)
                other_base = {j: _base_margin(tgt_img, pair.target_idx, j) for j in other_concepts}
            finally:
                if hasattr(src_img, "close"):
                    src_img.close()

            h_s_norm = activations[pair.source_idx : pair.source_idx + 1].to(device).float() / activation_scale
            h_t_norm = activations[pair.target_idx : pair.target_idx + 1].to(device).float() / activation_scale

            ice_delta = sae.compute_interchange_delta(
                h_norm_source=h_s_norm,
                h_norm_target=h_t_norm,
                concept_idx=c,
                activation_scale=activation_scale,
            )

            expected_sign = 1.0 if m_src >= m_tgt else -1.0
            deltas_to_eval: list[tuple[str, torch.Tensor]] = [(method_name, ice_delta)]
            if random_baseline is not None:
                deltas_to_eval.append(
                    (
                        "RandomDirection",
                        random_baseline.compute_norm_matched_delta(
                            c, ice_delta, sign=expected_sign
                        ),
                    )
                )
            if diff_means_baseline is not None:
                deltas_to_eval.append(
                    (
                        "DiffMeans",
                        diff_means_baseline.compute_norm_matched_delta(
                            c, ice_delta, sign=expected_sign
                        ),
                    )
                )

            try:
                for m_name, delta in deltas_to_eval:
                    m_new = float(
                        vlm_probe.score_with_intervention(
                            tgt_img, finding, delta=delta, grad=False
                        ).item()
                    )
                    target_change = m_new - m_tgt
                    signed_shift = target_change * expected_sign
                    orig_gap = abs(m_src - m_tgt)
                    new_gap = abs(m_src - m_new)
                    gap_red = (orig_gap - new_gap) / max(orig_gap, 1e-6)

                    off_shifts: list[float] = []
                    for j in other_concepts:
                        m_j_new = float(
                            vlm_probe.score_with_intervention(
                                tgt_img, findings[j], delta=delta, grad=False
                            ).item()
                        )
                        off_shifts.append(abs(m_j_new - other_base[j]))

                    records.append(
                        {
                            "method": m_name,
                            "target_finding": finding,
                            "direction": pair.direction,
                            "source_idx": pair.source_idx,
                            "target_idx": pair.target_idx,
                            "exact_match_score": pair.exact_match_score,
                            "source_margin": m_src,
                            "target_margin_before": m_tgt,
                            "target_margin_after": m_new,
                            "target_margin_change": target_change,
                            "signed_target_shift": signed_shift,
                            "gap_before": orig_gap,
                            "gap_after": new_gap,
                            "gap_reduction_fraction": gap_red,
                            "mean_abs_offtarget_shift": float(np.mean(off_shifts)) if off_shifts else 0.0,
                            "delta_l2_norm": float(delta.norm().item()),
                        }
                    )
            finally:
                if hasattr(tgt_img, "close"):
                    tgt_img.close()

    return pd.DataFrame(records)
