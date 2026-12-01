"""Stage 2: Intervention-aware ICE training with gradients through the frozen VLM."""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image

from ice.config import ICETrainingConfig
from ice.data.chexpert import InterchangePair, build_matched_pairs, load_chexpert_image
from ice.models.sae import ClinicalTopKSAE
from ice.training.losses import (
    clinical_concept_loss,
    interchange_loss,
    monotonicity_loss,
    sae_reconstruction_loss,
    sparsity_loss,
    specificity_loss,
)


def _sample_epoch_pairs(
    labels_np: np.ndarray,
    indices: np.ndarray,
    findings: Sequence[str],
    metadata_df: pd.DataFrame | None,
    cfg: ICETrainingConfig,
    seed: int,
) -> list[InterchangePair]:
    per_concept = max(1, cfg.pairs_per_epoch // len(findings))
    all_pairs: list[InterchangePair] = []
    for c in range(len(findings)):
        pairs = build_matched_pairs(
            labels=labels_np,
            indices=indices,
            concept_idx=c,
            metadata_df=metadata_df,
            match_unrelated=cfg.match_unrelated_labels,
            match_view=cfg.match_view,
            bidirectional=cfg.bidirectional,
            max_pairs=per_concept,
            seed=seed + c,
        )
        all_pairs.extend(pairs)
    rng = np.random.default_rng(seed)
    rng.shuffle(all_pairs)
    return all_pairs


def train_ice_intervention_aware(
    sae: ClinicalTopKSAE,
    vlm_probe: Any,
    activations: torch.Tensor,
    labels: torch.Tensor,
    paths: Sequence[str],
    findings: Sequence[str],
    baseline_margins: dict[tuple[str, str], float],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    activation_scale: float,
    cfg: ICETrainingConfig,
    data_root: Path | None = None,
    metadata_df: pd.DataFrame | None = None,
    image_loader: Callable[[int], Image.Image | Any] | None = None,
    normalize_decoder: bool = True,
    seed: int = 42,
    logger: Any | None = None,
) -> dict[str, Any]:
    """Fine-tune or train ICE with latent interchange + specificity feedback from frozen VLM.

    Only ``sae`` parameters are optimized; ``vlm_probe`` stays frozen while gradients flow
    through it into the residual-preserving delta ``H'_t - H_t``.
    """
    sae_device = next(sae.parameters()).device
    labels_np = labels.cpu().numpy()

    def _get_image(idx: int) -> Any:
        if image_loader is not None:
            return image_loader(idx)
        if data_root is None:
            raise ValueError("Either data_root or image_loader must be provided.")
        return load_chexpert_image(data_root, paths[idx])

    def _baseline_margin(idx: int, concept_idx: int) -> float:
        key = (paths[idx], findings[concept_idx])
        if key in baseline_margins:
            return float(baseline_margins[key])
        img = _get_image(idx)
        try:
            with torch.no_grad():
                m = float(vlm_probe.score_with_intervention(img, findings[concept_idx], delta=None, grad=False).item())
            baseline_margins[key] = m
            return m
        finally:
            if hasattr(img, "close"):
                img.close()

    def _pair_step(pair: InterchangePair, train: bool) -> dict[str, float]:
        s_idx = pair.source_idx
        t_idx = pair.target_idx
        c = pair.concept_idx

        h_pair = torch.cat([activations[s_idx : s_idx + 1], activations[t_idx : t_idx + 1]], dim=0)
        y_pair = torch.cat([labels[s_idx : s_idx + 1], labels[t_idx : t_idx + 1]], dim=0)

        h_norm = h_pair.to(sae_device).float() / activation_scale
        y_true = y_pair.to(sae_device).float()

        h_hat, z, c_logits = sae(h_norm)
        l_recon = sae_reconstruction_loss(h_hat, h_norm)
        l_concept = clinical_concept_loss(c_logits, y_true)
        l_sparse = sparsity_loss(z, n_anchors=sae.n_anchors)

        h_s_norm = h_norm[0:1]
        h_t_norm = h_norm[1:2]
        delta_t = sae.compute_interchange_delta(
            h_norm_source=h_s_norm,
            h_norm_target=h_t_norm,
            concept_idx=c,
            activation_scale=activation_scale,
        )

        target_img = _get_image(t_idx)
        try:
            m_inter_target = vlm_probe.score_with_intervention(
                target_img, findings[c], delta=delta_t, grad=train
            )
            m_src_ref = _baseline_margin(s_idx, c)
            l_inter = interchange_loss(m_inter_target, m_src_ref, huber_delta=cfg.huber_delta)

            other_concepts = [j for j in range(len(findings)) if j != c]
            other_inter: list[torch.Tensor] = []
            other_orig: list[float] = []
            for j in other_concepts:
                m_j = vlm_probe.score_with_intervention(
                    target_img, findings[j], delta=delta_t, grad=train
                )
                other_inter.append(m_j)
                other_orig.append(_baseline_margin(t_idx, j))

            l_spec = specificity_loss(
                other_inter, other_orig, huber_delta=cfg.huber_delta
            ).to(sae_device)

            l_mono = torch.zeros((), device=sae_device)
            if cfg.lambda_monotonicity > 0.0:
                delta_low = sae.compute_anchor_scale_delta(
                    h_t_norm, concept_idx=c, strength=0.5, activation_scale=activation_scale
                )
                delta_high = sae.compute_anchor_scale_delta(
                    h_t_norm, concept_idx=c, strength=1.5, activation_scale=activation_scale
                )
                m_low = vlm_probe.score_with_intervention(
                    target_img, findings[c], delta=delta_low, grad=train
                )
                m_high = vlm_probe.score_with_intervention(
                    target_img, findings[c], delta=delta_high, grad=train
                )
                l_mono = monotonicity_loss(m_low, m_high, expected_sign=1.0).to(sae_device)
        finally:
            if hasattr(target_img, "close"):
                target_img.close()

        total_loss = (
            cfg.lambda_recon * l_recon
            + cfg.lambda_concept * l_concept
            + cfg.lambda_sparse * l_sparse
            + cfg.lambda_interchange * l_inter.to(sae_device)
            + cfg.lambda_specificity * l_spec
            + cfg.lambda_monotonicity * l_mono
        )

        if train:
            scaled = total_loss / max(1, cfg.grad_accum_steps)
            scaled.backward()

        return {
            "loss": float(total_loss.item()),
            "recon": float(l_recon.item()),
            "concept": float(l_concept.item()),
            "interchange": float(l_inter.item()),
            "specificity": float(l_spec.item()),
            "monotonicity": float(l_mono.item()),
        }

    optimizer = torch.optim.AdamW(
        sae.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    val_pairs = _sample_epoch_pairs(
        labels_np=labels_np,
        indices=val_idx,
        findings=findings,
        metadata_df=metadata_df,
        cfg=cfg,
        seed=seed + 10_000,
    )
    if not val_pairs:
        raise RuntimeError("No valid counterfactual pairs found in validation split.")

    history: list[dict[str, float]] = []
    best_val = float("inf")
    best_state = copy.deepcopy(sae.state_dict())

    for epoch in range(cfg.epochs):
        train_pairs = _sample_epoch_pairs(
            labels_np=labels_np,
            indices=train_idx,
            findings=findings,
            metadata_df=metadata_df,
            cfg=cfg,
            seed=seed + epoch * 101,
        )
        if not train_pairs:
            raise RuntimeError("No valid counterfactual pairs found in training split.")

        sae.train()
        optimizer.zero_grad(set_to_none=True)
        train_metrics: list[dict[str, float]] = []

        for step_idx, pair in enumerate(train_pairs, start=1):
            metrics = _pair_step(pair, train=True)
            train_metrics.append(metrics)

            if step_idx % cfg.grad_accum_steps == 0 or step_idx == len(train_pairs):
                torch.nn.utils.clip_grad_norm_(sae.parameters(), cfg.grad_clip)
                optimizer.step()
                if normalize_decoder:
                    sae.normalize_decoder_()
                optimizer.zero_grad(set_to_none=True)

        sae.eval()
        val_metrics: list[dict[str, float]] = []
        with torch.no_grad():
            for pair in val_pairs:
                val_metrics.append(_pair_step(pair, train=False))

        avg_tr = {f"train_{k}": float(np.mean([m[k] for m in train_metrics])) for k in train_metrics[0]}
        avg_va = {f"val_{k}": float(np.mean([m[k] for m in val_metrics])) for k in val_metrics[0]}
        row = {"epoch": epoch + 1, **avg_tr, **avg_va}
        history.append(row)

        if row["val_loss"] < best_val:
            best_val = row["val_loss"]
            best_state = copy.deepcopy(sae.state_dict())

        if logger is not None:
            logger.info(
                "ICE Epoch %02d/%02d | train=%.4f (inter=%.4f, spec=%.4f) | val=%.4f (inter=%.4f, spec=%.4f)",
                epoch + 1,
                cfg.epochs,
                row["train_loss"],
                row["train_interchange"],
                row["train_specificity"],
                row["val_loss"],
                row["val_interchange"],
                row["val_specificity"],
            )

    sae.load_state_dict(best_state)
    sae.eval()
    return {
        "best_val_loss": best_val,
        "history": history,
    }
