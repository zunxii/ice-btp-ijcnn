"""Download and materialize CheXpert and MedGemma 1.5 4B locally for standalone offline runs."""

from __future__ import annotations

import argparse
import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from huggingface_hub.errors import HfHubHTTPError
from PIL import Image
from tqdm.auto import tqdm

from ice.config import PROJECT_ROOT, load_config, load_dotenv, resolve_path
from ice.data.chexpert import load_chexpert_dataframe, resolve_chexpert_image_path
from ice.utils.logging import get_logger

HF_CHEXPERT_REPO = "danjacobellis/chexpert"

_SEX_MAP = {0: "Male", 1: "Female"}
_VIEW_TYPE_MAP = {0: "Frontal", 1: "Lateral"}
_AP_PA_MAP = {0: "AP", 1: "PA", 2: np.nan}
_FINDING_MAP = {0: np.nan, 1: -1.0, 2: 0.0, 3: 1.0}
_FINDING_COLS = [
    "No Finding",
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
]


def verify_chexpert(data_root: Path, csv_name: str, findings: list[str], logger) -> bool:
    csv_path = data_root / csv_name
    if not csv_path.is_file():
        return False
    df = load_chexpert_dataframe(data_root, csv_name, findings=findings, frontal_only=True)
    if df.empty:
        return False
    sample_img = resolve_chexpert_image_path(data_root, str(df.iloc[0]["Path"]))
    if not sample_img.is_file():
        raise FileNotFoundError(f"CheXpert CSV found at {csv_path}, but image missing: {sample_img}")
    logger.info(
        "CheXpert verified locally at %s (%s frontal rows=%d, sample=%s)",
        data_root,
        csv_name,
        len(df),
        sample_img,
    )
    return True


def _materialize_hf_parquet_split(
    parquet_files: list[str],
    data_root: Path,
    out_csv_name: str,
    logger,
) -> Path:
    all_rows: list[pd.DataFrame] = []
    for repo_file in parquet_files:
        local_pq = hf_hub_download(
            repo_id=HF_CHEXPERT_REPO,
            filename=repo_file,
            repo_type="dataset",
        )
        table = pq.read_table(local_pq)
        df = table.to_pandas()

        for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Extracting {Path(repo_file).name}"):
            rel_path = Path(str(row["Path"]))
            if rel_path.parts and rel_path.parts[0].startswith("CheXpert-v1.0"):
                rel_path = Path(*rel_path.parts[1:])
            dest_img = data_root / rel_path
            if not dest_img.is_file():
                dest_img.parent.mkdir(parents=True, exist_ok=True)
                img_data = row["image"]
                raw_bytes = img_data["bytes"] if isinstance(img_data, dict) else img_data
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    im.convert("RGB").save(dest_img, format="JPEG", quality=95)

        meta_df = df.drop(columns=["image"]).copy()
        meta_df["Sex"] = meta_df["Sex"].map(_SEX_MAP)
        meta_df["Frontal/Lateral"] = meta_df["Frontal/Lateral"].map(_VIEW_TYPE_MAP)
        meta_df["AP/PA"] = meta_df["AP/PA"].map(_AP_PA_MAP)
        for col in _FINDING_COLS:
            if col in meta_df.columns:
                meta_df[col] = meta_df[col].map(_FINDING_MAP)
        all_rows.append(meta_df)

    merged = pd.concat(all_rows, ignore_index=True)
    out_csv = data_root / out_csv_name
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_csv, index=False)
    logger.info("Materialized %s (%d rows) into %s", out_csv_name, len(merged), data_root)
    return out_csv


def setup_chexpert(
    data_root: Path,
    csv_name: str,
    findings: list[str],
    local_chexpert_dir: str | None,
    include_train: bool,
    max_train_shards: int | None,
    logger,
) -> bool:
    if verify_chexpert(data_root, csv_name, findings, logger):
        return True

    if local_chexpert_dir:
        src = Path(local_chexpert_dir).expanduser().resolve()
        if not src.exists():
            raise FileNotFoundError(f"--local-chexpert-dir does not exist: {src}")
        data_root.parent.mkdir(parents=True, exist_ok=True)
        if not data_root.exists():
            os.symlink(src, data_root)
            logger.info("Linked local CheXpert %s -> %s", src, data_root)
        return verify_chexpert(data_root, csv_name, findings, logger)

    logger.info("Downloading CheXpert directly from Hugging Face (%s)...", HF_CHEXPERT_REPO)
    api = HfApi()
    repo_files = sorted(s.rfilename for s in api.dataset_info(HF_CHEXPERT_REPO).siblings)

    val_parquets = [f for f in repo_files if f.startswith("data/validation-") and f.endswith(".parquet")]
    if not (data_root / "valid.csv").is_file() and val_parquets:
        _materialize_hf_parquet_split(val_parquets, data_root, "valid.csv", logger)

    if include_train or csv_name == "train.csv":
        train_parquets = [f for f in repo_files if f.startswith("data/train-") and f.endswith(".parquet")]
        if max_train_shards is not None:
            train_parquets = train_parquets[:max_train_shards]
        if not (data_root / "train.csv").is_file() and train_parquets:
            _materialize_hf_parquet_split(train_parquets, data_root, "train.csv", logger)

    return verify_chexpert(data_root, csv_name, findings, logger)


def setup_medgemma(model_id: str, local_model_dir: Path | None, logger) -> bool:
    if local_model_dir is not None and (local_model_dir / "config.json").is_file():
        has_weights = any(local_model_dir.glob("*.safetensors")) or any(local_model_dir.glob("*.bin"))
        if has_weights:
            logger.info("MedGemma already downloaded locally at %s", local_model_dir)
            return True

    token = os.environ.get("HF_TOKEN") or None
    logger.info(
        "Downloading %s into %s...",
        model_id,
        local_model_dir if local_model_dir is not None else "HF cache",
    )
    try:
        kwargs = {"repo_id": model_id, "token": token}
        if local_model_dir is not None:
            local_model_dir.mkdir(parents=True, exist_ok=True)
            kwargs["local_dir"] = str(local_model_dir)
        local_dir = snapshot_download(**kwargs)
    except (HfHubHTTPError, OSError) as exc:
        logger.warning(
            "Cannot download gated model %s (%s). Set HF_TOKEN in .env "
            "with accepted MedGemma terms on Hugging Face, then re-run setup_assets.py.",
            model_id,
            repr(exc),
        )
        return False

    logger.info("MedGemma ready locally at %s", local_dir)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and materialize CheXpert and MedGemma locally (no Kaggle required)."
    )
    parser.add_argument("--config", default="configs/pilot.yaml", help="Path to YAML config.")
    parser.add_argument("--local-chexpert-dir", default=None, help="Existing local CheXpert folder.")
    parser.add_argument(
        "--include-train",
        action="store_true",
        help="Also download and extract CheXpert train split (~11 GB across 23 shards).",
    )
    parser.add_argument(
        "--max-train-shards",
        type=int,
        default=None,
        help="Optional cap on number of CheXpert train parquet shards to download.",
    )
    parser.add_argument("--skip-model", action="store_true", help="Skip MedGemma download/check.")
    parser.add_argument("--skip-data", action="store_true", help="Skip CheXpert download/check.")
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    cfg = load_config(args.config)
    logger = get_logger("ice.setup")

    data_ok = True
    model_ok = True
    if not args.skip_data:
        data_ok = setup_chexpert(
            data_root=resolve_path(cfg.data.data_root),
            csv_name=cfg.data.csv_name,
            findings=cfg.data.findings,
            local_chexpert_dir=args.local_chexpert_dir,
            include_train=args.include_train,
            max_train_shards=args.max_train_shards,
            logger=logger,
        )
    if not args.skip_model:
        local_model_dir = (
            resolve_path(cfg.model.local_model_dir) if cfg.model.local_model_dir else None
        )
        model_ok = setup_medgemma(cfg.model.model_id, local_model_dir, logger)

    if not (data_ok and model_ok):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
