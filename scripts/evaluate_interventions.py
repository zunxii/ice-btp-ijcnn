"""Evaluate Clinical SAE, ICE, Random Direction, and Diff-of-Means interventions."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch

from ice.config import PROJECT_ROOT, load_config, resolve_path
from ice.data.chexpert import load_chexpert_image
from ice.eval.interventions import (
    run_dose_response_experiment,
    run_interchange_and_specificity_experiment,
    verify_noop_and_gradient,
)
from ice.eval.metrics import (
    evaluate_sae_representation,
    summarize_dose_response,
    summarize_interchange,
)
from ice.models.baselines import DiffMeansBaseline, RandomDirectionBaseline
from ice.models.medgemma import MedGemmaProbe
from ice.models.sae import ClinicalTopKSAE
from ice.utils.logging import get_logger
from ice.utils.seeding import save_run_manifest, seed_everything


def _load_clinical_sae(ckpt_path, cfg, n_concepts: int, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sae = ClinicalTopKSAE(
        input_dim=cfg.sae.input_dim,
        latent_dim=cfg.sae.latent_dim,
        top_k=cfg.sae.top_k,
        n_concepts=n_concepts,
        anchors_per_finding=cfg.sae.anchors_per_finding,
        anchor_activation=cfg.sae.anchor_activation,
        softplus_beta=cfg.sae.softplus_beta,
        concept_scale=cfg.sae.concept_scale,
    ).to(device)
    sae.load_state_dict(ckpt["state_dict"])
    sae.eval()
    return sae, float(ckpt["activation_scale"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full ICE interventional evaluation suite.")
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg.experiment.seed)
    out_dir = resolve_path(cfg.experiment.output_dir)
    logger = get_logger("ice.evaluate", out_dir / "evaluate.log")
    save_run_manifest(out_dir, cfg.to_dict(), PROJECT_ROOT)

    cache = torch.load(resolve_path(cfg.data.activations_cache), map_location="cpu", weights_only=False)
    H: torch.Tensor = cache["activations"]
    Y: torch.Tensor = cache["labels"]
    paths: list[str] = cache["paths"]
    findings: list[str] = cache["findings"]
    metadata_df = pd.DataFrame(cache["metadata"]) if "metadata" in cache else None
    train_idx = np.asarray(cache["train_idx"], dtype=np.int64)
    eval_idx = np.asarray(cache[f"{args.split}_idx"], dtype=np.int64)

    baseline_csv = resolve_path(cfg.data.baseline_csv)
    baseline_margins = (
        pd.read_csv(baseline_csv).set_index(["csv_path", "finding"])["margin"].astype(float).to_dict()
        if baseline_csv.is_file()
        else {}
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    probe = MedGemmaProbe(cfg.model)
    data_root = resolve_path(cfg.data.data_root)

    # 1. No-op and gradient feasibility sanity check
    sanity_idx = int(eval_idx[0])
    sanity_img = load_chexpert_image(data_root, paths[sanity_idx])
    try:
        sanity_results = [
            verify_noop_and_gradient(
                probe, sanity_img, finding, cached_activation=H[sanity_idx]
            )
            for finding in findings
        ]
    finally:
        sanity_img.close()
    (out_dir / "sanity_checks.json").write_text(json.dumps(sanity_results, indent=2), encoding="utf-8")
    logger.info("No-op & gradient feasibility checks passed for %d findings.", len(sanity_results))

    # 2. Fit Random and DiffMeans baselines on training split
    rand_baseline = RandomDirectionBaseline.from_seed(
        n_concepts=len(findings), hidden_dim=cfg.sae.input_dim, seed=cfg.experiment.seed
    )
    diff_means = DiffMeansBaseline.fit(H[train_idx], Y[train_idx])

    models_to_eval: list[tuple[str, str]] = []
    if (out_dir / "clinical_sae.pt").is_file():
        models_to_eval.append(("ClinicalSAE", str(out_dir / "clinical_sae.pt")))
    if (out_dir / "ice_model.pt").is_file():
        models_to_eval.append(("ICE", str(out_dir / "ice_model.pt")))

    if not models_to_eval:
        raise FileNotFoundError(f"No trained checkpoints found in {out_dir}")

    all_summaries: dict[str, dict] = {}
    all_interchange_dfs: list[pd.DataFrame] = []

    for idx_m, (label, ckpt_path) in enumerate(models_to_eval):
        sae, scale = _load_clinical_sae(ckpt_path, cfg, len(findings), device)
        rep_metrics = evaluate_sae_representation(
            sae, H, Y, train_idx, eval_idx, scale, findings, device,
            active_threshold=cfg.evaluation.active_threshold,
        )

        dose_df = run_dose_response_experiment(
            sae=sae,
            vlm_probe=probe,
            activations=H,
            labels=Y,
            paths=paths,
            findings=findings,
            eval_idx=eval_idx,
            activation_scale=scale,
            strengths=cfg.evaluation.dose_strengths,
            max_images_per_finding=cfg.evaluation.max_dose_images_per_finding,
            data_root=data_root,
            baseline_margins=baseline_margins,
        )
        dose_df.to_csv(out_dir / f"{label.lower()}_dose_response_{args.split}.csv", index=False)

        inter_df = run_interchange_and_specificity_experiment(
            sae=sae,
            vlm_probe=probe,
            activations=H,
            labels=Y,
            paths=paths,
            findings=findings,
            eval_idx=eval_idx,
            activation_scale=scale,
            method_name=label,
            max_pairs_per_finding=cfg.evaluation.max_interchange_pairs_per_finding,
            data_root=data_root,
            metadata_df=metadata_df,
            baseline_margins=baseline_margins,
            random_baseline=rand_baseline if idx_m == 0 else None,
            diff_means_baseline=diff_means if idx_m == 0 else None,
            seed=cfg.experiment.seed,
        )
        all_interchange_dfs.append(inter_df)

        all_summaries[label] = {
            "representation": rep_metrics,
            "dose_response": summarize_dose_response(dose_df),
        }

    combined_inter = pd.concat(all_interchange_dfs, ignore_index=True)
    combined_inter.to_csv(out_dir / f"interchange_comparison_{args.split}.csv", index=False)
    interchange_summary = summarize_interchange(combined_inter)

    final_report = {
        "split": args.split,
        "sanity_checks": sanity_results,
        "models": all_summaries,
        "interchange_comparison": interchange_summary,
    }
    report_path = out_dir / f"evaluation_report_{args.split}.json"
    report_path.write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    logger.info("Evaluation report written to %s", report_path)


if __name__ == "__main__":
    main()
