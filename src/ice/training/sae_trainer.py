"""Stage 1 trainers for ClinicalTopKSAE and StandardTopKSAE."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from ice.config import SAETrainingConfig
from ice.models.sae import ClinicalTopKSAE, StandardTopKSAE
from ice.training.losses import clinical_concept_loss, sae_reconstruction_loss, sparsity_loss


def _make_loader(
    activations: torch.Tensor,
    labels: torch.Tensor,
    indices: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    ds = TensorDataset(activations[indices], labels[indices])
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def train_clinical_sae(
    sae: ClinicalTopKSAE,
    activations: torch.Tensor,
    labels: torch.Tensor,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    cfg: SAETrainingConfig,
    device: torch.device,
    normalize_decoder: bool = True,
    logger: Any | None = None,
) -> dict[str, Any]:
    """Train a ClinicalTopKSAE on cached activations with optional dead-anchor revival."""
    sae = sae.to(device)
    activation_scale = float(activations[train_idx].float().square().mean().sqrt().item())
    if activation_scale <= 0.0:
        raise ValueError("Computed non-positive activation_scale.")

    train_loader = _make_loader(activations, labels, train_idx, cfg.batch_size, shuffle=True)
    val_loader = _make_loader(activations, labels, val_idx, cfg.batch_size, shuffle=False)

    def _compute_loss(h_norm: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, ...]:
        h_hat, z, logits = sae(h_norm)
        recon = sae_reconstruction_loss(h_hat, h_norm)
        concept = clinical_concept_loss(logits, y)
        sparse = sparsity_loss(
            z,
            n_anchors=sae.n_anchors,
            anchor_weight=cfg.lambda_anchor_l1,
            free_weight=cfg.lambda_free_l1,
        )
        loss = cfg.lambda_recon * recon + cfg.lambda_concept * concept + sparse
        return loss, recon, concept

    optimizer = torch.optim.AdamW(
        sae.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    history: list[dict[str, float]] = []
    best_val = float("inf")
    best_state = copy.deepcopy(sae.state_dict())

    for epoch in range(cfg.epochs):
        sae.train()
        train_stats = []
        for h, y in train_loader:
            h_norm = h.to(device).float() / activation_scale
            y = y.to(device).float()

            optimizer.zero_grad(set_to_none=True)
            loss, recon, concept = _compute_loss(h_norm, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(sae.parameters(), cfg.grad_clip)
            optimizer.step()
            if normalize_decoder:
                sae.normalize_decoder_()

            train_stats.append([loss.item(), recon.item(), concept.item()])

        if cfg.revive_dead_anchors and epoch == 1:
            with torch.no_grad():
                sample_h = activations[train_idx].to(device).float() / activation_scale
                revived = sae.revive_dead_anchors_(sample_h, dead_threshold=cfg.dead_threshold)
            if revived and logger is not None:
                logger.info("Revived dead clinical anchors after epoch 2: %s", revived)

        sae.eval()
        val_stats = []
        with torch.no_grad():
            for h, y in val_loader:
                h_norm = h.to(device).float() / activation_scale
                y = y.to(device).float()
                loss, recon, concept = _compute_loss(h_norm, y)
                val_stats.append([loss.item(), recon.item(), concept.item()])

        tr = np.mean(train_stats, axis=0)
        va = np.mean(val_stats, axis=0)
        row = {
            "epoch": epoch + 1,
            "train_loss": float(tr[0]),
            "train_recon": float(tr[1]),
            "train_concept": float(tr[2]),
            "val_loss": float(va[0]),
            "val_recon": float(va[1]),
            "val_concept": float(va[2]),
        }
        history.append(row)

        if va[0] < best_val:
            best_val = float(va[0])
            best_state = copy.deepcopy(sae.state_dict())

        if logger is not None:
            logger.info(
                "SAE Epoch %02d/%02d | train=%.4f (recon=%.4f, concept=%.4f) | val=%.4f",
                epoch + 1,
                cfg.epochs,
                row["train_loss"],
                row["train_recon"],
                row["train_concept"],
                row["val_loss"],
            )

    sae.load_state_dict(best_state)
    sae.eval()
    return {
        "activation_scale": activation_scale,
        "best_val_loss": best_val,
        "history": history,
    }


def train_standard_sae(
    sae: StandardTopKSAE,
    activations: torch.Tensor,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    cfg: SAETrainingConfig,
    device: torch.device,
    normalize_decoder: bool = True,
    logger: Any | None = None,
) -> dict[str, Any]:
    """Train an unsupervised StandardTopKSAE baseline."""
    sae = sae.to(device)
    activation_scale = float(activations[train_idx].float().square().mean().sqrt().item())
    dummy_labels = torch.zeros((len(activations), 1), dtype=torch.float32)
    train_loader = _make_loader(activations, dummy_labels, train_idx, cfg.batch_size, shuffle=True)
    val_loader = _make_loader(activations, dummy_labels, val_idx, cfg.batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(
        sae.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    history: list[dict[str, float]] = []
    best_val = float("inf")
    best_state = copy.deepcopy(sae.state_dict())

    for epoch in range(cfg.epochs):
        sae.train()
        train_stats = []
        for h, _ in train_loader:
            h_norm = h.to(device).float() / activation_scale
            optimizer.zero_grad(set_to_none=True)
            h_hat, z = sae(h_norm)
            recon = sae_reconstruction_loss(h_hat, h_norm)
            sparse = sparsity_loss(z, n_anchors=0, free_weight=cfg.lambda_free_l1)
            loss = cfg.lambda_recon * recon + sparse
            loss.backward()
            torch.nn.utils.clip_grad_norm_(sae.parameters(), cfg.grad_clip)
            optimizer.step()
            if normalize_decoder:
                sae.normalize_decoder_()
            train_stats.append([loss.item(), recon.item()])

        sae.eval()
        val_stats = []
        with torch.no_grad():
            for h, _ in val_loader:
                h_norm = h.to(device).float() / activation_scale
                h_hat, z = sae(h_norm)
                recon = sae_reconstruction_loss(h_hat, h_norm)
                sparse = sparsity_loss(z, n_anchors=0, free_weight=cfg.lambda_free_l1)
                loss = cfg.lambda_recon * recon + sparse
                val_stats.append([loss.item(), recon.item()])

        tr = np.mean(train_stats, axis=0)
        va = np.mean(val_stats, axis=0)
        row = {
            "epoch": epoch + 1,
            "train_loss": float(tr[0]),
            "train_recon": float(tr[1]),
            "val_loss": float(va[0]),
            "val_recon": float(va[1]),
        }
        history.append(row)
        if va[0] < best_val:
            best_val = float(va[0])
            best_state = copy.deepcopy(sae.state_dict())
        if logger is not None:
            logger.info(
                "StdSAE Epoch %02d/%02d | train=%.4f (recon=%.4f) | val=%.4f",
                epoch + 1,
                cfg.epochs,
                row["train_loss"],
                row["train_recon"],
                row["val_loss"],
            )

    sae.load_state_dict(best_state)
    sae.eval()
    return {
        "activation_scale": activation_scale,
        "best_val_loss": best_val,
        "history": history,
    }
