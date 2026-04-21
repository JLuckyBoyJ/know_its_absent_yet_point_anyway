#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vlm_object_detection_hallu.experiments.baseline_runner import run_baseline_inference
from vlm_object_detection_hallu.experiments.steering_vector_runner import (
    run_create_steering_vector,
    run_generate_hidden_states,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Resume experiment.")
    parser.add_argument(
        "--type",
        required=True,
        choices=["baseline_inference", "generate_hidden_states", "create_steering_vector"],
        help="Experiment type.",
    )
    parser.add_argument("--config", required=True, help="Path to experiment YAML config.")
    parser.add_argument("--run-id", required=True, help="Existing run id.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional sample cap.")
    parser.add_argument("--max-pairs", type=int, default=None, help="Optional pair cap.")
    parser.add_argument("--batch-size", type=int, default=None, help="Optional batch size override.")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    if args.type == "baseline_inference":
        run_dir = run_baseline_inference(
            config_path=config_path,
            run_id=args.run_id,
            resume=True,
            max_samples=args.max_samples,
            batch_size_override=args.batch_size,
        )
    elif args.type == "generate_hidden_states":
        run_dir = run_generate_hidden_states(
            config_path=config_path,
            run_id=args.run_id,
            resume=True,
            max_pairs=args.max_pairs,
            batch_size_override=args.batch_size,
        )
    elif args.type == "create_steering_vector":
        run_dir = run_create_steering_vector(
            config_path=config_path,
            run_id=args.run_id,
            resume=True,
        )
    else:
        raise ValueError(f"Unsupported experiment type: {args.type}")

    print(f"Resume finished. Artifacts: {run_dir}")


if __name__ == "__main__":
    main()
