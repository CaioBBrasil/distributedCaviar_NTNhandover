#!/usr/bin/env python3
"""Evaluate Holder, Oracle-SE and Max-Elevation on the proposed 60-UE env."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import pandas as pd

from scripts.evaluate_trained_agents_60 import (
    aggregate_per_ue,
    aggregate_steps,
    aggregate_summary,
    standardise_transitions,
)


BASELINES = ("holder", "oracle_se", "max_elevation")


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    run = root / "results/comparison_60_runs/run_20260908_111704"
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=run)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=root / "Dataset/dataframe/resultsns3_60.pkl",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-evaluation", action="store_true")
    return parser.parse_args()


def write_collection(transitions: pd.DataFrame, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    steps = aggregate_steps(transitions)
    per_ue = aggregate_per_ue(transitions)
    summary = aggregate_summary(transitions, steps)
    transitions.to_csv(output / "transitions.csv", index=False)
    steps.to_csv(output / "steps.csv", index=False)
    per_ue.to_csv(output / "per_ue.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    run_root = args.run_root.expanduser().resolve()
    dataset = args.dataset.expanduser().resolve()
    output = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else run_root / "evaluation/baselines"
    )
    if not dataset.exists():
        raise FileNotFoundError(dataset)

    if not args.skip_evaluation:
        command = [
            str(project_root / ".rl_env/bin/python"),
            "-m",
            "scripts.evaluate_baseline_policies",
            "--case", "proposed",
            "--dataframe", str(dataset),
            "--output-dir", str(output),
            "--policies", *BASELINES,
            "--oracle-lookahead", "1",
            "--n-candidates", "17",
            "--max-channels-per-sat", "8",
            "--load-balance-threshold", "0.70",
            "--candidate-order", "distance",
            "--seed", str(args.seed),
        ]
        print("running:", " ".join(command), flush=True)
        subprocess.run(command, check=True)

    frames = []
    for baseline in BASELINES:
        path = output / "proposed" / baseline / "transitions.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing baseline result: {path}")
        frames.append(standardise_transitions(path, baseline))
    baseline_transitions = pd.concat(frames, ignore_index=True, sort=False)
    combined = output / "combined"
    write_collection(baseline_transitions, combined)
    (combined / "metadata.json").write_text(
        json.dumps(
            {
                "dataset": str(dataset),
                "seed": args.seed,
                "environment": "proposed",
                "methods": list(BASELINES),
                "oracle_lookahead_steps": 1,
                "holder_forced_selection": "seeded_random",
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    trained_path = run_root / "evaluation/combined/transitions.csv"
    if trained_path.exists():
        trained = pd.read_csv(trained_path, low_memory=False)
        all_methods = pd.concat(
            [trained, baseline_transitions], ignore_index=True, sort=False
        )
        write_collection(all_methods, run_root / "evaluation/all_methods")

    summary = pd.read_csv(combined / "summary.csv")
    print(summary.to_string(index=False))
    print(f"baseline_results={combined}")
    if trained_path.exists():
        print(f"all_methods_results={run_root / 'evaluation/all_methods'}")


if __name__ == "__main__":
    main()
