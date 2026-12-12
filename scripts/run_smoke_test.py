#!/usr/bin/env python3
"""Single-command end-to-end smoke test executing Stages A -> B -> Feasibility -> C -> Baselines -> Eval."""

from __future__ import annotations

import argparse
import importlib.util
import time
from pathlib import Path

from qsea.utils.io import load_config


def _load_script_module(script_name: str):
    script_path = Path(__file__).resolve().parent / script_name
    spec = importlib.util.spec_from_file_location(script_path.stem, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load script module {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run full Q-SEA synthetic end-to-end pipeline (Stages A -> B -> Feasibility -> C -> Baselines -> Eval)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/smoke_test.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--gate-mode",
        type=str,
        default=None,
        choices=["single_gate", "two_gate", "no_gate", "both"],
        help="Override Q-SEA gate variant(s) to train & evaluate (default: config model.gate_modes).",
    )
    args = parser.parse_args()
    config = load_config(args.config)

    t0 = time.perf_counter()
    print("=" * 80)
    print(f"Running Q-SEA End-to-End Pipeline: {config.get('experiment_name')}")
    print("=" * 80)

    _load_script_module("01_prepare_data.py").run_prepare_data(config)
    _load_script_module("02_encode_and_mine.py").run_encode_and_mine(config)
    _load_script_module("03_fit_stage_a.py").run_fit_stage_a(config)
    _load_script_module("04_build_stage_b_oracle.py").run_build_stage_b(config)
    _load_script_module("05_feasibility_check.py").run_feasibility_stage(config)
    _load_script_module("06_train_qsea.py").run_train_qsea(config, gate_mode=args.gate_mode)
    _load_script_module("07_train_baselines.py").run_train_baselines(config)
    _load_script_module("08_evaluate_and_test.py").run_evaluation(config, gate_mode=args.gate_mode)

    elapsed = time.perf_counter() - t0
    print("=" * 80)
    print(f"Smoke test completed cleanly in {elapsed:.2f}s. Artifacts saved to: {config['output_dir']}")
    print("=" * 80)


if __name__ == "__main__":
    main()
