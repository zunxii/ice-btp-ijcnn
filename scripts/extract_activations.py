"""Extract and cache frozen MedGemma projector activations and patient-level splits."""

from __future__ import annotations

import argparse

import torch
from tqdm.auto import tqdm

from ice.config import PROJECT_ROOT, load_config, resolve_path
from ice.data.chexpert import (
    load_chexpert_dataframe,
    load_chexpert_image,
    patient_level_split,
)
from ice.models.medgemma import MedGemmaProbe
from ice.utils.logging import get_logger
from ice.utils.seeding import save_run_manifest, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and cache MedGemma projector activations.")
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--force", action="store_true", help="Re-extract even if cache exists.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg.experiment.seed)
    out_dir = resolve_path(cfg.experiment.output_dir)
    logger = get_logger("ice.extract", out_dir / "extract.log")
    save_run_manifest(out_dir, cfg.to_dict(), PROJECT_ROOT)

    cache_path = resolve_path(cfg.data.activations_cache)
    if cache_path.is_file() and not args.force:
        logger.info("Activation cache already exists at %s (pass --force to overwrite)", cache_path)
        return

    data_root = resolve_path(cfg.data.data_root)
    df = load_chexpert_dataframe(
        data_root=data_root,
        csv_name=cfg.data.csv_name,
        findings=cfg.data.findings,
        frontal_only=cfg.data.frontal_only,
        uncertainty_policy=cfg.data.uncertainty_policy,
        max_images=cfg.data.max_images,
        seed=cfg.data.split_seed,
    )

    probe = MedGemmaProbe(cfg.model)
    prompt_finding = cfg.data.findings[0]

    activations: list[torch.Tensor] = []
    labels: list[list[float]] = []
    paths: list[str] = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Extracting activations"):
        csv_path = str(row["Path"])
        img = load_chexpert_image(data_root, csv_path)
        try:
            h = probe.extract_activation(img, prompt_finding)
        finally:
            img.close()
        if not torch.isfinite(h).all():
            raise RuntimeError(f"Non-finite activation detected for {csv_path}")
        activations.append(h)
        labels.append([float(row[f]) for f in cfg.data.findings])
        paths.append(csv_path)

    H = torch.stack(activations)
    Y = torch.tensor(labels, dtype=torch.float32)

    train_idx, val_idx, test_idx = patient_level_split(
        paths=paths,
        labels=Y.numpy(),
        train_ratio=cfg.data.train_ratio,
        val_ratio=cfg.data.val_ratio,
        test_ratio=cfg.data.test_ratio,
        seed=cfg.data.split_seed,
    )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "activations": H,
            "labels": Y,
            "paths": paths,
            "metadata": df.to_dict(orient="list"),
            "findings": list(cfg.data.findings),
            "hook": cfg.model.hook_target,
            "train_idx": train_idx.tolist(),
            "val_idx": val_idx.tolist(),
            "test_idx": test_idx.tolist(),
        },
        cache_path,
    )
    logger.info(
        "Saved activations %s and labels %s to %s (%.2f MB) | split train=%d val=%d test=%d",
        tuple(H.shape),
        tuple(Y.shape),
        cache_path,
        cache_path.stat().st_size / 1024**2,
        len(train_idx),
        len(val_idx),
        len(test_idx),
    )


if __name__ == "__main__":
    main()
