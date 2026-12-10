#!/usr/bin/env python3
"""Combine trained-agent and baseline evaluation CSVs without overwriting them."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from scripts.evaluate_baselines_60 import write_collection


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trained-dir", type=Path, required=True)
    parser.add_argument("--baselines-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-ues", type=int, required=True)
    return parser.parse_args()


def transitions_path(directory: Path) -> Path:
    direct = directory / "transitions.csv"
    combined = directory / "combined" / "transitions.csv"
    if direct.exists():
        return direct
    if combined.exists():
        return combined
    raise FileNotFoundError(f"No transitions.csv found below {directory}")


def main() -> None:
    args = parse_args()
    output = args.output_dir.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing evaluation: {output}")

    trained_path = transitions_path(args.trained_dir.expanduser().resolve())
    baselines_path = transitions_path(args.baselines_dir.expanduser().resolve())
    trained = pd.read_csv(trained_path, low_memory=False)
    baselines = pd.read_csv(baselines_path, low_memory=False)
    transitions = pd.concat([trained, baselines], ignore_index=True, sort=False)
    transitions["dataset_ues"] = args.dataset_ues
    write_collection(transitions, output)

    metadata = {
        "dataset_ues": args.dataset_ues,
        "trained_source": str(trained_path),
        "baselines_source": str(baselines_path),
        "methods": sorted(transitions["method"].dropna().unique().tolist()),
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"all_methods_results={output}")


if __name__ == "__main__":
    main()
