"""Evaluate frozen MedGemma zero-shot logit-margin baseline on CheXpert."""

from __future__ import annotations

import argparse
import json

import pandas as pd
from tqdm.auto import tqdm

from ice.config import PROJECT_ROOT, load_config, resolve_path
from ice.data.chexpert import load_chexpert_dataframe, load_chexpert_image
from ice.eval.metrics import evaluate_baseline_predictions
from ice.models.medgemma import MedGemmaProbe
from ice.utils.logging import get_logger
from ice.utils.seeding import save_run_manifest, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MedGemma baseline probing on CheXpert.")
    parser.add_argument("--config", default="configs/pilot.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg.experiment.seed)
    out_dir = resolve_path(cfg.experiment.output_dir)
    logger = get_logger("ice.baseline", out_dir / "baseline.log")
    save_run_manifest(out_dir, cfg.to_dict(), PROJECT_ROOT)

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
    logger.info("Loaded %d images from %s/%s", len(df), data_root, cfg.data.csv_name)

    baseline_csv = resolve_path(cfg.data.baseline_csv)
    baseline_csv.parent.mkdir(parents=True, exist_ok=True)

    if baseline_csv.is_file():
        old = pd.read_csv(baseline_csv).drop_duplicates(subset=["csv_path", "finding"], keep="last")
        records = old.to_dict("records")
        completed = {(r["csv_path"], r["finding"]) for r in records}
        logger.info("Resuming baseline from %s (%d completed)", baseline_csv, len(completed))
    else:
        records = []
        completed = set()

    probe = MedGemmaProbe(cfg.model)

    pbar = tqdm(total=len(df) * len(cfg.data.findings), initial=len(completed), desc="Baseline")
    for _, row in df.iterrows():
        csv_path = str(row["Path"])
        missing = [f for f in cfg.data.findings if (csv_path, f) not in completed]
        if not missing:
            continue

        image = load_chexpert_image(data_root, csv_path)
        try:
            for finding in missing:
                res = probe.score_image(image, finding)
                res.update(
                    {
                        "csv_path": csv_path,
                        "finding": finding,
                        "ground_truth": int(row[finding]),
                    }
                )
                records.append(res)
                completed.add((csv_path, finding))
                if len(records) % 10 == 0:
                    pd.DataFrame(records).to_csv(baseline_csv, index=False)
                pbar.update(1)
        finally:
            image.close()

    pbar.close()
    baseline_df = pd.DataFrame(records)
    baseline_df.to_csv(baseline_csv, index=False)
    logger.info("Saved %d baseline predictions to %s", len(baseline_df), baseline_csv)

    metrics = evaluate_baseline_predictions(baseline_df, cfg.data.findings)
    metrics_path = out_dir / "baseline_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    for finding, stats in metrics.items():
        logger.info(
            "%s | n=%d | acc=%.4f | bal_acc=%.4f | f1=%.4f | auroc=%.4f | invalid=%d",
            finding,
            stats["samples"],
            stats["accuracy"],
            stats["balanced_accuracy"],
            stats["f1"],
            stats["auroc"],
            stats["invalid_greedy_tokens"],
        )


if __name__ == "__main__":
    main()
