"""End-to-end reproducible pipeline runner for ICE pilot and full IJCNN experiments."""

from __future__ import annotations

import argparse
import subprocess
import sys

from ice.config import PROJECT_ROOT


def _run(script: str, config: str, extra_args: list[str] | None = None) -> None:
    cmd = [sys.executable, str(PROJECT_ROOT / "scripts" / script), "--config", config]
    if extra_args:
        cmd.extend(extra_args)
    print(f"\n>>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run complete ICE pipeline sequentially.")
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--skip-setup", action="store_true")
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--skip-extract", action="store_true")
    parser.add_argument("--skip-sae", action="store_true")
    parser.add_argument("--skip-ice", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--also-standard-sae", action="store_true")
    parser.add_argument("--eval-split", choices=["val", "test"], default="test")
    args = parser.parse_args()

    if not args.skip_setup:
        _run("setup_assets.py", args.config)
    if not args.skip_baseline:
        _run("run_baseline.py", args.config)
    if not args.skip_extract:
        _run("extract_activations.py", args.config)
    if not args.skip_sae:
        extra = ["--also-standard-sae"] if args.also_standard_sae else []
        _run("train_sae.py", args.config, extra)
    if not args.skip_ice:
        _run("train_ice.py", args.config)
    if not args.skip_eval:
        _run("evaluate_interventions.py", args.config, ["--split", args.eval_split])


if __name__ == "__main__":
    main()
