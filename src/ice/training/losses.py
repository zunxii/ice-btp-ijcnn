"""Loss functions for ICE: reconstruction, concept grounding, sparsity, and interventions."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def sae_reconstruction_loss(h_hat: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """Mean squared activation reconstruction loss."""
    return F.mse_loss(h_hat, h)


def clinical_concept_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Multi-label clinical concept BCE loss."""
    return F.binary_cross_entropy_with_logits(logits, targets)


def sparsity_loss(
    z: torch.Tensor,
    n_anchors: int = 0,
    anchor_weight: float = 0.01,
    free_weight: float = 0.001,
) -> torch.Tensor:
    """Weighted L1 sparsity penalty across clinical anchors and free latents."""
    if n_anchors <= 0:
        return free_weight * z.abs().mean()
    anchor_l1 = z[..., :n_anchors].abs().mean()
    free_l1 = z[..., n_anchors:].abs().mean()
    return anchor_weight * anchor_l1 + free_weight * free_l1


def interchange_loss(
    intervened_margin: torch.Tensor,
    source_margin: torch.Tensor | float,
    huber_delta: float = 1.0,
) -> torch.Tensor:
    """Huber loss pulling intervened target margin toward the source diagnostic margin."""
    target = torch.as_tensor(
        source_margin,
        device=intervened_margin.device,
        dtype=intervened_margin.dtype,
    )
    return F.huber_loss(intervened_margin, target, delta=huber_delta)


def specificity_loss(
    intervened_other_margins: list[torch.Tensor],
    original_other_margins: list[torch.Tensor | float],
    huber_delta: float = 1.0,
) -> torch.Tensor:
    """Sum of Huber penalties discouraging unintended shifts on unrelated findings."""
    if not intervened_other_margins:
        return torch.tensor(0.0)
    total = torch.zeros(
        (),
        device=intervened_other_margins[0].device,
        dtype=intervened_other_margins[0].dtype,
    )
    for m_new, m_orig in zip(intervened_other_margins, original_other_margins):
        ref = torch.as_tensor(m_orig, device=m_new.device, dtype=m_new.dtype)
        total = total + F.huber_loss(m_new, ref, delta=huber_delta)
    return total


def monotonicity_loss(
    margin_low: torch.Tensor,
    margin_high: torch.Tensor,
    expected_sign: float = 1.0,
    margin_gap: float = 0.0,
) -> torch.Tensor:
    """Hinge penalty encouraging consistent directional response as strength increases."""
    diff = (margin_high - margin_low) * expected_sign
    return F.relu(margin_gap - diff)
