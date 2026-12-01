"""Configuration schema, YAML loading, and .env environment helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_dotenv(env_path: Path | None = None) -> dict[str, str]:
    """Load key=value pairs from .env into os.environ without overwriting existing vars."""
    path = env_path or (PROJECT_ROOT / ".env")
    loaded: dict[str, str] = {}
    if not path.is_file():
        return loaded

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ and value:
            os.environ[key] = value
            loaded[key] = value
    return loaded


def resolve_path(path_str: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve a relative path against project root (or custom base_dir)."""
    p = Path(path_str)
    if p.is_absolute():
        return p
    return (base_dir or PROJECT_ROOT) / p


@dataclass
class ExperimentConfig:
    name: str = "pilot_medgemma_chexpert"
    seed: int = 42
    output_dir: str = "outputs/experiments/pilot"


@dataclass
class ModelConfig:
    model_id: str = "google/medgemma-1.5-4b-it"
    local_model_dir: str | None = "models/medgemma-1.5-4b-it"
    local_files_only: bool = False
    dtype: str = "bfloat16"
    device_map: str = "auto"
    hook_target: str = "model.model.multi_modal_projector"
    yes_token: str = "Yes"
    no_token: str = "No"
    expected_yes_id: int | None = 10784
    expected_no_id: int | None = 3771
    prompt_template: str = (
        "Answer with exactly one word: Yes or No. Does this chest X-ray show {finding}?"
    )
    gradient_checkpointing: bool = True


@dataclass
class DataConfig:
    dataset: str = "chexpert"
    data_root: str = "data/chexpert"
    csv_name: str = "valid.csv"
    eval_csv_name: str | None = None
    frontal_only: bool = True
    findings: list[str] = field(default_factory=lambda: ["Pleural Effusion", "Cardiomegaly"])
    uncertainty_policy: str = "ignore"
    max_images: int | None = None
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    split_seed: int = 42
    activations_cache: str = "outputs/activations/pilot_projector_activations.pt"
    baseline_csv: str = "outputs/predictions/pilot_medgemma_baseline.csv"


@dataclass
class SAEConfig:
    input_dim: int = 2560
    latent_dim: int = 5120
    top_k: int = 32
    n_anchors: int = 8
    anchors_per_finding: int = 4
    anchor_activation: str = "softplus"
    softplus_beta: float = 1.0
    concept_scale: float = 5.0
    normalize_decoder: bool = True


@dataclass
class SAETrainingConfig:
    batch_size: int = 4
    epochs: int = 10
    lr: float = 3.0e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    lambda_recon: float = 1.0
    lambda_concept: float = 2.0
    lambda_anchor_l1: float = 0.01
    lambda_free_l1: float = 0.001
    revive_dead_anchors: bool = True
    dead_threshold: float = 0.01


@dataclass
class ICETrainingConfig:
    epochs: int = 5
    lr: float = 1.0e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    grad_accum_steps: int = 4
    pairs_per_epoch: int = 48
    match_unrelated_labels: bool = True
    match_view: bool = True
    bidirectional: bool = True
    lambda_recon: float = 1.0
    lambda_concept: float = 1.0
    lambda_sparse: float = 0.001
    lambda_interchange: float = 1.0
    lambda_specificity: float = 1.0
    lambda_monotonicity: float = 0.0
    huber_delta: float = 1.0


@dataclass
class EvaluationConfig:
    dose_strengths: list[float] = field(default_factory=lambda: [0.0, 0.5, 1.0, 1.5, 2.0])
    max_dose_images_per_finding: int = 10
    max_interchange_pairs_per_finding: int = 20
    active_threshold: float = 0.01


@dataclass
class ICEPipelineConfig:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    sae: SAEConfig = field(default_factory=SAEConfig)
    sae_training: SAETrainingConfig = field(default_factory=SAETrainingConfig)
    ice_training: ICETrainingConfig = field(default_factory=ICETrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)


def _merge_dataclass(cls: type, data: dict[str, Any] | None) -> Any:
    if not data:
        return cls()
    valid_fields = cls.__dataclass_fields__.keys()
    filtered = {k: v for k, v in data.items() if k in valid_fields}
    return cls(**filtered)


def load_config(config_path: str | Path) -> ICEPipelineConfig:
    """Load an ICEPipelineConfig from a YAML file and apply .env overrides."""
    load_dotenv()
    resolved = resolve_path(config_path)
    raw = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}

    cfg = ICEPipelineConfig(
        experiment=_merge_dataclass(ExperimentConfig, raw.get("experiment")),
        model=_merge_dataclass(ModelConfig, raw.get("model")),
        data=_merge_dataclass(DataConfig, raw.get("data")),
        sae=_merge_dataclass(SAEConfig, raw.get("sae")),
        sae_training=_merge_dataclass(SAETrainingConfig, raw.get("sae_training")),
        ice_training=_merge_dataclass(ICETrainingConfig, raw.get("ice_training")),
        evaluation=_merge_dataclass(EvaluationConfig, raw.get("evaluation")),
    )

    if os.environ.get("ICE_CHEXPERT_DIR"):
        cfg.data.data_root = os.environ["ICE_CHEXPERT_DIR"]

    expected_anchors = len(cfg.data.findings) * cfg.sae.anchors_per_finding
    if cfg.sae.n_anchors != expected_anchors:
        raise ValueError(
            f"sae.n_anchors ({cfg.sae.n_anchors}) must equal "
            f"len(data.findings) * sae.anchors_per_finding ({expected_anchors})."
        )
    return cfg
