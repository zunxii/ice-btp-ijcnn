"""Unit tests for StandardTopKSAE, ClinicalTopKSAE, and steering baselines."""

from __future__ import annotations

import torch

from ice.models.baselines import DiffMeansBaseline, RandomDirectionBaseline
from ice.models.sae import ClinicalTopKSAE, StandardTopKSAE


def test_standard_topk_sae_sparsity_and_unit_decoder():
    sae = StandardTopKSAE(input_dim=32, latent_dim=128, top_k=8)
    col_norms = sae.decoder.weight.norm(dim=0)
    assert torch.allclose(col_norms, torch.ones_like(col_norms), atol=1e-5)

    x = torch.randn(2, 6, 32)
    x_hat, z = sae(x)
    assert x_hat.shape == x.shape
    assert z.shape == (2, 6, 128)
    assert (z > 0).sum(dim=-1).max().item() <= 8


def test_clinical_sae_softplus_and_relu_variants():
    for act in ("softplus", "relu"):
        sae = ClinicalTopKSAE(
            input_dim=32,
            latent_dim=64,
            top_k=12,
            n_concepts=2,
            anchors_per_finding=4,
            anchor_activation=act,
        )
        x = torch.randn(3, 5, 32)
        x_hat, z, logits = sae(x)
        assert x_hat.shape == x.shape
        assert z.shape == (3, 5, 64)
        assert logits.shape == (3, 2)
        # Free features occupy indices 8..64 with top_k - 8 = 4 active max
        assert (z[..., 8:] > 0).sum(dim=-1).max().item() <= 4
        if act == "softplus":
            assert (z[..., :8] > 0).all()


def test_residual_preserving_interchange_exact_identity():
    """Verify H' = D(Z') + R matches H + scale * W_D[:, A_c] (Z'_{A_c} - Z_{A_c})."""
    sae = ClinicalTopKSAE(input_dim=16, latent_dim=40, top_k=10, n_concepts=2, anchors_per_finding=3)
    scale = 0.4
    h_s = torch.randn(1, 4, 16)
    h_t = torch.randn(1, 4, 16)

    z_s = sae.encode(h_s / scale)
    z_t = sae.encode(h_t / scale)
    residual_t = h_t - scale * sae.decoder(z_t)

    z_t_prime = z_t.clone()
    z_t_prime[..., :3] = z_s[..., :3]
    h_t_prime_explicit = scale * sae.decoder(z_t_prime) + residual_t

    delta = sae.compute_interchange_delta(h_s / scale, h_t / scale, concept_idx=0, activation_scale=scale)
    h_t_prime_delta = h_t + delta

    assert torch.allclose(h_t_prime_explicit, h_t_prime_delta, atol=1e-5)


def test_steering_baselines_norm_matched():
    ref_delta = torch.randn(1, 4, 16)
    rand_b = RandomDirectionBaseline.from_seed(n_concepts=2, hidden_dim=16, seed=7)
    d_rand = rand_b.compute_norm_matched_delta(0, ref_delta, sign=1.0)
    assert torch.allclose(d_rand.norm(dim=-1), ref_delta.norm(dim=-1), atol=1e-5)

    acts = torch.randn(10, 4, 16)
    labels = torch.tensor([[i % 2, (i + 1) % 2] for i in range(10)], dtype=torch.float32)
    diff_b = DiffMeansBaseline.fit(acts, labels)
    d_diff = diff_b.compute_norm_matched_delta(1, ref_delta, sign=-1.0)
    assert torch.allclose(d_diff.norm(dim=-1), ref_delta.norm(dim=-1), atol=1e-5)
