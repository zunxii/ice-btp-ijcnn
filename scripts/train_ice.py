"""Stage 2: Intervention-aware ICE training with gradients through frozen MedGemma."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch

from ice.config import PROJECT_ROOT, load_config, resolve_path
from ice.eval.metrics import evaluate_sae_representation
from ice.models.medgemma import MedGemmaProbe
from ice.models.sae import ClinicalTopKSAE
from ice.training.ice_trainer import train_ice_intervention_aware
from ice.utils.logging import get_logger
from ice.utils.seeding import save_run_manifest, seed_everything


def _load_baseline_margins(baseline_csv) -> dict[tuple[str, str], float]:
    if not baseline_csv.is_file():
        return {}
    df = pd.read_csv(baseline_csv)
    return df.set_index(["csv_path", "finding"])["margin"].astype(float).to_dict()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ICE with VLM intervention feedback.")
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument(
        "--init-ckpt",
        default=None,
        help="Optional Clinical SAE checkpoint (defaults to <output_dir>/clinical_sae.pt).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg.experiment.seed)
    out_dir = resolve_path(cfg.experiment.output_dir)
    logger = get_logger("ice.train_ice", out_dir / "train_ice.log")
    save_run_manifest(out_dir, cfg.to_dict(), PROJECT_ROOT)

    cache = torch.load(resolve_path(cfg.data.activations_cache), map_location="cpu", weights_only=False)
    H: torch.Tensor = cache["activations"]
    Y: torch.Tensor = cache["labels"]
    paths: list[str] = cache["paths"]
    findings: list[str] = cache["findings"]
    metadata_df = pd.DataFrame(cache["metadata"]) if "metadata" in cache else None
    train_idx = np.asarray(cache["train_idx"], dtype=np.int64)
    val_idx = np.asarray(cache["val_idx"], dtype=np.int64)
    test_idx = np.asarray(cache["test_idx"], dtype=np.int64)

    init_ckpt_path = resolve_path(args.init_ckpt) if args.init_ckpt else (out_dir / "clinical_sae.pt")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    sae = ClinicalTopKSAE(
        input_dim=cfg.sae.input_dim,
        latent_dim=cfg.sae.latent_dim,
        top_k=cfg.sae.top_k,
        n_concepts=len(findings),
        anchors_per_finding=cfg.sae.anchors_per_finding,
        anchor_activation=cfg.sae.anchor_activation,
        softplus_beta=cfg.sae.softplus_beta,
        concept_scale=cfg.sae.concept_scale,
    ).to(device)

    if init_ckpt_path.is_file():
        ckpt = torch.load(init_ckpt_path, map_location="cpu", weights_only=False)
        sae.load_state_dict(ckpt["state_dict"])
        activation_scale = float(ckpt["activation_scale"])
        logger.info("Initialized ICE from Stage 1 checkpoint %s (scale=%.4f)", init_ckpt_path, activation_scale)
    else:
        activation_scale = float(H[train_idx].float().square().mean().sqrt().item())
        logger.warning("No Stage 1 checkpoint found at %s; starting ICE from scratch.", init_ckpt_path)

    probe = MedGemmaProbe(cfg.model)
    if cfg.model.gradient_checkpointing:
        probe.enable_gradient_checkpointing()
        logger.info("Enabled gradient checkpointing on frozen MedGemma.")

    baseline_margins = _load_baseline_margins(resolve_path(cfg.data.baseline_csv))
    data_root = resolve_path(cfg.data.data_root)

    ice_res = train_ice_intervention_aware(
        sae=sae,
        vlm_probe=probe,
        activations=H,
        labels=Y,
        paths=paths,
        findings=findings,
        baseline_margins=baseline_margins,
        train_idx=train_idx,
        val_idx=val_idx,
        activation_scale=activation_scale,
        cfg=cfg.ice_training,
        data_root=data_root,
        metadata_df=metadata_df,
        normalize_decoder=cfg.sae.normalize_decoder,
        seed=cfg.experiment.seed,
        logger=logger,
    )

    test_metrics = evaluate_sae_representation(
        sae, H, Y, train_idx, test_idx, activation_scale, findings, device,
        active_threshold=cfg.evaluation.active_threshold,
    )
    ice_ckpt = out_dir / "ice_model.pt"
    torch.save(
        {
            "state_dict": {k: v.detach().cpu() for k, v in sae.state_dict().items()},
            "activation_scale": activation_scale,
            "sae_config": cfg.to_dict()["sae"],
            "findings": findings,
            "train_idx": train_idx.tolist(),
            "val_idx": val_idx.tolist(),
            "test_idx": test_idx.tolist(),
            "history": ice_res["history"],
        },
        ice_ckpt,
    )
    pd.DataFrame(ice_res["history"]).to_csv(out_dir / "ice_training_history.csv", index=False)
    (out_dir / "ice_model_metrics.json").write_text(
        json.dumps({"test": test_metrics, "best_val_loss": ice_res["best_val_loss"]}, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "Saved intervention-trained ICE to %s | test R2=%.4f",
        ice_ckpt,
        test_metrics["relative_recon_score"],
    )


if __name__ == "__main__":
    main()
