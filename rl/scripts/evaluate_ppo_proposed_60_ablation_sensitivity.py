#!/usr/bin/env python3
"""Evaluate the 60-UE PPO ablation/sensitivity checkpoints consistently."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.evaluate_trained_agents_60 import (
    aggregate_per_ue,
    aggregate_steps,
    aggregate_summary,
    standardise_transitions,
)


@dataclass(frozen=True)
class EvaluationJob:
    method: str
    run_dir: Path
    group: str
    load_balance_mask: bool
    persistent_preparation: bool
    beta: float
    min_ho_gain: float
    rescue_bonus: float

    @property
    def seed_dir(self) -> Path:
        return self.run_dir / "proposed" / "seed_0"

    @property
    def checkpoint(self) -> Path:
        return self.seed_dir / "checkpoints" / "final"

    @property
    def env_config(self) -> Path:
        return self.seed_dir / "env_config.json"


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    default_training = (
        root
        / "results/ppo_proposed_60_ablation_sensitivity/run_20261207_104415"
    )
    default_reference = root / "results/comparison_60_runs/run_20260908_111704"
    timestamp = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-run", type=Path, default=default_training)
    parser.add_argument("--reference-run", type=Path, default=default_reference)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=root / "Dataset/dataframe/resultsns3_60.pkl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            root
            / "results/evaluation_ppo_proposed_60_ablation_sensitivity"
            / timestamp
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--parallel", type=int, default=4)
    return parser.parse_args()


def build_jobs(training_run: Path, reference_run: Path) -> list[EvaluationJob]:
    return [
        EvaluationJob(
            "ppo_proposed_full",
            reference_run / "rllib",
            "reference",
            True,
            True,
            0.70,
            0.20,
            0.70,
        ),
        EvaluationJob(
            "ablation_no_load_mask",
            training_run / "no_load_mask",
            "ablation",
            False,
            True,
            0.70,
            0.20,
            0.70,
        ),
        EvaluationJob(
            "ablation_no_rescue_bonus",
            training_run / "no_rescue_bonus",
            "ablation",
            True,
            True,
            0.70,
            0.20,
            0.0,
        ),
        EvaluationJob(
            "ablation_no_gain_margin",
            training_run / "no_gain_margin",
            "ablation",
            True,
            True,
            0.70,
            0.0,
            0.70,
        ),
        EvaluationJob(
            "ablation_no_preparation_persistence",
            training_run / "no_preparation_persistence",
            "ablation",
            True,
            False,
            0.70,
            0.20,
            0.70,
        ),
        EvaluationJob(
            "sensitivity_beta_0_60",
            training_run / "beta_0_60",
            "sensitivity_beta",
            True,
            True,
            0.60,
            0.20,
            0.70,
        ),
        EvaluationJob(
            "sensitivity_beta_0_80",
            training_run / "beta_0_80",
            "sensitivity_beta",
            True,
            True,
            0.80,
            0.20,
            0.70,
        ),
        EvaluationJob(
            "sensitivity_min_gain_0_10",
            training_run / "min_gain_0_10",
            "sensitivity_min_gain",
            True,
            True,
            0.70,
            0.10,
            0.70,
        ),
        EvaluationJob(
            "sensitivity_min_gain_0_30",
            training_run / "min_gain_0_30",
            "sensitivity_min_gain",
            True,
            True,
            0.70,
            0.30,
            0.70,
        ),
    ]


def validate_jobs(jobs: list[EvaluationJob], dataset: Path) -> None:
    missing: list[Path] = []
    if not dataset.is_file():
        missing.append(dataset)
    for job in jobs:
        if not job.checkpoint.is_dir():
            missing.append(job.checkpoint)
        if not job.env_config.is_file():
            missing.append(job.env_config)
    if missing:
        formatted = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(f"Required evaluation inputs are missing:\n{formatted}")


def enrich(frame: pd.DataFrame, job: EvaluationJob) -> pd.DataFrame:
    frame["experiment_group"] = job.group
    frame["load_balance_mask"] = job.load_balance_mask
    frame["persistent_preparation"] = job.persistent_preparation
    frame["beta"] = job.beta
    frame["min_ho_gain"] = job.min_ho_gain
    frame["rescue_bonus"] = job.rescue_bonus
    frame["dataset_ues"] = 60
    return frame


def add_article_metrics(summary: pd.DataFrame) -> pd.DataFrame:
    output = summary.copy()
    ue_steps = output["ue_steps"].replace(0, np.nan)
    n_ues = output["n_ues"].replace(0, np.nan)
    successes = output["cho_success_count"].replace(0, np.nan)
    output["service_unavailability_pct"] = (
        100.0 * (1.0 - output["service_availability"])
    )
    output["hof_per_1000_ue_steps"] = 1000.0 * output["hof_count"] / ue_steps
    output["cho_attempts_per_ue"] = output["cho_execution_attempt_count"] / n_ues
    output["successful_chos_per_ue"] = output["cho_success_count"] / n_ues
    output["preparation_changes_per_successful_cho"] = (
        output["preparation_changed_count"] / successes
    )
    return output


def add_reference_deltas(summary: pd.DataFrame) -> pd.DataFrame:
    output = summary.copy()
    reference_rows = output.loc[output["method"].eq("ppo_proposed_full")]
    if len(reference_rows) != 1:
        raise ValueError("Expected exactly one ppo_proposed_full reference row")
    reference = reference_rows.iloc[0]
    metrics = (
        "serving_esbps_mean_all",
        "service_unavailability_pct",
        "hof_per_1000_ue_steps",
        "cho_success_rate",
        "preparation_changes_per_successful_cho",
        "successful_chos_per_ue",
    )
    for metric in metrics:
        output[f"delta_{metric}_vs_full"] = output[metric] - reference[metric]
    return output


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    training_run = args.training_run.expanduser().resolve()
    reference_run = args.reference_run.expanduser().resolve()
    dataset = args.dataset.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing evaluation: {output}")
    output.mkdir(parents=True)
    logs_dir = output / "logs"
    raw_dir = output / "raw"
    logs_dir.mkdir()
    raw_dir.mkdir()

    jobs = build_jobs(training_run, reference_run)
    validate_jobs(jobs, dataset)
    ray_root = Path(tempfile.mkdtemp(prefix="e60."))
    status_path = output / "status.tsv"
    status_path.write_text("method\tstatus\toutput\tlog\n", encoding="utf-8")
    status_lock = threading.Lock()

    def write_status(job: EvaluationJob, status: str, job_output: Path, log: Path) -> None:
        with status_lock, status_path.open("a", encoding="utf-8") as handle:
            handle.write(f"{job.method}\t{status}\t{job_output}\t{log}\n")

    def evaluate(index: int, job: EvaluationJob) -> tuple[EvaluationJob, Path]:
        job_output = raw_dir / job.method
        log = logs_dir / f"{job.method}.log"
        ray_dir = ray_root / f"r{index}"
        ray_dir.mkdir()
        write_status(job, "starting", job_output, log)
        command = [
            str(root / ".rl_env/bin/python"),
            "-m",
            "scripts.rllib.evaluate_ppo_multiagent",
            "--case",
            "proposed",
            "--checkpoint",
            str(job.checkpoint),
            "--env-config-json",
            str(job.env_config),
            "--measurement",
            str(dataset),
            "--output-dir",
            str(job_output),
            "--seed",
            str(args.seed),
            "--num-gpus",
            "0",
        ]
        environment = os.environ.copy()
        environment["RAY_TMPDIR"] = str(ray_dir)
        environment["PYTHONUNBUFFERED"] = "1"
        with log.open("w", encoding="utf-8") as handle:
            result = subprocess.run(
                command,
                cwd=root,
                env=environment,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if result.returncode != 0:
            write_status(job, "failed", job_output, log)
            raise RuntimeError(f"Evaluation failed for {job.method}; see {log}")
        write_status(job, "completed", job_output, log)
        return job, job_output / "transitions.csv"

    completed: list[tuple[EvaluationJob, Path]] = []
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=max(1, args.parallel)) as executor:
        futures = {
            executor.submit(evaluate, index, job): job
            for index, job in enumerate(jobs)
        }
        for future in as_completed(futures):
            job = futures[future]
            try:
                completed.append(future.result())
                print(f"completed={job.method}", flush=True)
            except Exception as exc:  # continue to preserve successful evaluations
                errors.append(str(exc))
                print(f"failed={job.method}: {exc}", flush=True)

    if errors:
        raise RuntimeError("\n".join(errors))

    job_by_method = {job.method: job for job in jobs}
    frames = []
    for job, transitions_path in completed:
        frame = standardise_transitions(transitions_path, job.method)
        frames.append(enrich(frame, job))
    transitions = pd.concat(frames, ignore_index=True, sort=False)
    method_order = [job.method for job in jobs]
    transitions["method"] = pd.Categorical(
        transitions["method"], categories=method_order, ordered=True
    )
    transitions = transitions.sort_values(
        ["method", "time_idx", "agent"], kind="stable"
    ).reset_index(drop=True)
    transitions["method"] = transitions["method"].astype(str)

    steps = aggregate_steps(transitions)
    per_ue = aggregate_per_ue(transitions)
    summary = aggregate_summary(transitions, steps)
    for frame in (steps, per_ue, summary):
        for method, job in job_by_method.items():
            mask = frame["method"].eq(method)
            frame.loc[mask, "experiment_group"] = job.group
            frame.loc[mask, "load_balance_mask"] = job.load_balance_mask
            frame.loc[mask, "persistent_preparation"] = job.persistent_preparation
            frame.loc[mask, "beta"] = job.beta
            frame.loc[mask, "min_ho_gain"] = job.min_ho_gain
            frame.loc[mask, "rescue_bonus"] = job.rescue_bonus
            frame.loc[mask, "dataset_ues"] = 60

    summary = add_reference_deltas(add_article_metrics(summary))
    combined = output / "combined"
    combined.mkdir()
    transitions.to_csv(combined / "transitions.csv", index=False)
    steps.to_csv(combined / "steps.csv", index=False)
    per_ue.to_csv(combined / "per_ue.csv", index=False)
    summary.to_csv(combined / "summary.csv", index=False)
    summary.loc[
        summary["experiment_group"].isin(("reference", "ablation"))
    ].to_csv(combined / "ablation_summary.csv", index=False)
    summary.loc[
        summary["experiment_group"].isin(
            ("reference", "sensitivity_beta", "sensitivity_min_gain")
        )
    ].to_csv(combined / "sensitivity_summary.csv", index=False)

    metadata = {
        "dataset": str(dataset),
        "dataset_ues": 60,
        "seed": args.seed,
        "deterministic": True,
        "training_run": str(training_run),
        "reference_run": str(reference_run),
        "ray_tmp_root": str(ray_root),
        "methods": [
            {
                "method": job.method,
                "group": job.group,
                "checkpoint": str(job.checkpoint),
                "env_config": str(job.env_config),
                "load_balance_mask": job.load_balance_mask,
                "persistent_preparation": job.persistent_preparation,
                "beta": job.beta,
                "min_ho_gain": job.min_ho_gain,
                "rescue_bonus": job.rescue_bonus,
            }
            for job in jobs
        ],
    }
    (combined / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print(f"combined_results={combined}")


if __name__ == "__main__":
    main()
