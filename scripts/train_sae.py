"""Stage 1: Train ClinicalTopKSAE (and optional StandardTopKSAE baseline) on cached activations."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch

from ice.config import PROJECT_ROOT, load_config, resolve_path
from ice.eval.metrics import evaluate_sae_representation
from ice.models.sae import ClinicalTopKSAE, StandardTopKSAE
from ice.training.sae_trainer import train_clinical_sae, train_standard_sae
from ice.utils.logging import get_logger
from ice.utils.seeding import save_run_manifest, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 1 Clinical SAE (and optional Standard SAE).")
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--also-standard-sae", action="store_true", help="Also train unsupervised TopK SAE baseline.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg.experiment.seed)
    out_dir = resolve_path(cfg.experiment.output_dir)
    logger = get_logger("ice.train_sae", out_dir / "train_sae.log")
    save_run_manifest(out_dir, cfg.to_dict(), PROJECT_ROOT)

    cache_path = resolve_path(cfg.data.activations_cache)
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    H: torch.Tensor = cache["activations"]
    Y: torch.Tensor = cache["labels"]
    findings: list[str] = cache["findings"]
    train_idx = np.asarray(cache["train_idx"], dtype=np.int64)
    val_idx = np.asarray(cache["val_idx"], dtype=np.int64)
    test_idx = np.asarray(cache["test_idx"], dtype=np.int64)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info("Training ClinicalTopKSAE on device=%s | H=%s", device, tuple(H.shape))

    clinical_sae = ClinicalTopKSAE(
        input_dim=cfg.sae.input_dim,
        latent_dim=cfg.sae.latent_dim,
        top_k=cfg.sae.top_k,
        n_concepts=len(findings),
        anchors_per_finding=cfg.sae.anchors_per_finding,
        anchor_activation=cfg.sae.anchor_activation,
        softplus_beta=cfg.sae.softplus_beta,
        concept_scale=cfg.sae.concept_scale,
    )

    train_res = train_clinical_sae(
        sae=clinical_sae,
        activations=H,
        labels=Y,
        train_idx=train_idx,
        val_idx=val_idx,
        cfg=cfg.sae_training,
        device=device,
        normalize_decoder=cfg.sae.normalize_decoder,
        logger=logger,
    )

    scale = train_res["activation_scale"]
    val_metrics = evaluate_sae_representation(
        clinical_sae, H, Y, train_idx, val_idx, scale, findings, device,
        active_threshold=cfg.evaluation.active_threshold,
    )
    test_metrics = evaluate_sae_representation(
        clinical_sae, H, Y, train_idx, test_idx, scale, findings, device,
        active_threshold=cfg.evaluation.active_threshold,
    )

    val_h = H[val_idx].to(device).float() / scale
    active_anchors = clinical_sae.active_anchors_by_concept(
        val_h, active_threshold=cfg.evaluation.active_threshold
    )

    ckpt_path = out_dir / "clinical_sae.pt"
    torch.save(
        {
            "state_dict": {k: v.detach().cpu() for k, v in clinical_sae.state_dict().items()},
            "activation_scale": scale,
            "sae_config": cfg.to_dict()["sae"],
            "findings": findings,
            "train_idx": train_idx.tolist(),
            "val_idx": val_idx.tolist(),
            "test_idx": test_idx.tolist(),
            "active_anchors": active_anchors,
            "history": train_res["history"],
        },
        ckpt_path,
    )
    pd.DataFrame(train_res["history"]).to_csv(out_dir / "clinical_sae_history.csv", index=False)
    (out_dir / "clinical_sae_metrics.json").write_text(
        json.dumps({"val": val_metrics, "test": test_metrics, "active_anchors": active_anchors}, indent=2),
        encoding="utf-8",
    )

    logger.info(
        "Clinical SAE saved to %s | test R2=%.4f | active=%.2f | dead_rate=%.4f | active_anchors=%s",
        ckpt_path,
        test_metrics["relative_recon_score"],
        test_metrics["mean_active_features"],
        test_metrics["dead_feature_rate"],
        active_anchors,
    )
    for finding, c_stats in test_metrics.get("concepts", {}).items():
        logger.info("Test Concept AUROC [%s]: %.4f", finding, c_stats["auroc"])

    if args.also_standard_sae:
        std_sae = StandardTopKSAE(
            input_dim=cfg.sae.input_dim,
            latent_dim=cfg.sae.latent_dim,
            top_k=cfg.sae.top_k,
        )
        std_res = train_standard_sae(
            sae=std_sae,
            activations=H,
            train_idx=train_idx,
            val_idx=val_idx,
            cfg=cfg.sae_training,
            device=device,
            normalize_decoder=cfg.sae.normalize_decoder,
            logger=logger,
        )
        std_test = evaluate_sae_representation(
            std_sae, H, Y, train_idx, test_idx, std_res["activation_scale"], findings, device,
            active_threshold=cfg.evaluation.active_threshold,
        )
        std_ckpt = out_dir / "standard_sae.pt"
        torch.save(
            {
                "state_dict": {k: v.detach().cpu() for k, v in std_sae.state_dict().items()},
                "activation_scale": std_res["activation_scale"],
                "sae_config": cfg.to_dict()["sae"],
                "history": std_res["history"],
            },
            std_ckpt,
        )
        (out_dir / "standard_sae_metrics.json").write_text(
            json.dumps({"test": std_test}, indent=2), encoding="utf-8"
        )
        logger.info(
            "Standard TopK SAE saved to %s | test R2=%.4f | active=%.2f",
            std_ckpt,
            std_test["relative_recon_score"],
            std_test["mean_active_features"],
        )


if __name__ == "__main__":
    main()
