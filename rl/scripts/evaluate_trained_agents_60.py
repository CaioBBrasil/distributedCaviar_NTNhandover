#!/usr/bin/env python3
"""Evaluate the trained 60-UE QMIX and PPO agents and build plot-ready CSVs.

The evaluator runs one deterministic episode for each method on the same
dataframe. Outputs include per UE/timestamp transitions, per-timestamp metrics,
per-UE metrics and one aggregate row per method.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


EVENT_COLUMNS = (
    "preparation_changed",
    "preparation_cancelled",
    "prepared_target_expired",
    "desired_handover",
    "cho_execution_attempt",
    "cho_success",
    "cho_failure",
    "attach_attempt",
    "attach_success",
    "attach_failure",
    "forced_reconnect_attempt",
    "forced_reconnect_success",
    "forced_reconnect_failure",
    "hof",
    "outage",
    "invalid_action",
    "no_candidate",
)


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
    parser.add_argument("--qmix-checkpoint", type=Path, default=None)
    parser.add_argument("--ppo-checkpoint", type=Path, default=None)
    parser.add_argument("--ppo-paper-checkpoint", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--qmix-cuda", action="store_true")
    parser.add_argument("--ppo-gpus", type=float, default=0.0)
    parser.add_argument("--skip-qmix", action="store_true")
    parser.add_argument("--skip-ppo", action="store_true")
    parser.add_argument("--skip-ppo-paper", action="store_true")
    return parser.parse_args()


def latest_qmix_checkpoint(models_root: Path) -> Path:
    candidates: list[tuple[int, Path]] = []
    for run_dir in models_root.iterdir() if models_root.exists() else ():
        if not run_dir.is_dir():
            continue
        steps = [
            int(path.name)
            for path in run_dir.iterdir()
            if path.is_dir() and path.name.isdigit() and (path / "agent.th").exists()
        ]
        if steps:
            candidates.append((max(steps), run_dir))
    if not candidates:
        raise FileNotFoundError(f"No QMIX checkpoint found below {models_root}")
    return max(candidates, key=lambda item: item[0])[1]


def run_command(command: list[str], *, env: dict[str, str] | None = None) -> None:
    print("running:", " ".join(command), flush=True)
    subprocess.run(command, check=True, env=env)


def is_present(series: pd.Series) -> pd.Series:
    text = series.fillna("").astype(str).str.strip().str.lower()
    return ~text.isin(("", "none", "nan", "null"))


def numeric(series: pd.Series, default: float = 0.0) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(default)


def load_dict(value: Any) -> dict[str, float]:
    if isinstance(value, dict):
        data = value
    elif isinstance(value, str) and value.strip():
        try:
            data = json.loads(value)
        except json.JSONDecodeError:
            return {}
    else:
        return {}
    output = {}
    for key, item in data.items():
        try:
            output[str(key)] = float(item)
        except (TypeError, ValueError):
            continue
    return output


def load_balance_metrics(value: Any, capacity: int = 8) -> dict[str, float]:
    loads = np.asarray(list(load_dict(value).values()), dtype=float)
    active = loads[loads > 0]
    if loads.size == 0:
        return {
            "sat_load_total": 0.0,
            "sat_load_max": 0.0,
            "sat_load_mean_active": 0.0,
            "sat_load_std_active": 0.0,
            "sat_load_max_ratio": 0.0,
            "active_satellites": 0,
            "jain_load_index": 1.0,
        }
    jain = 1.0
    if active.size and np.square(active).sum() > 0:
        jain = float(np.square(active.sum()) / (active.size * np.square(active).sum()))
    return {
        "sat_load_total": float(loads.sum()),
        "sat_load_max": float(loads.max(initial=0.0)),
        "sat_load_mean_active": float(active.mean()) if active.size else 0.0,
        "sat_load_std_active": float(active.std()) if active.size else 0.0,
        "sat_load_max_ratio": float(loads.max(initial=0.0) / max(capacity, 1)),
        "active_satellites": int(active.size),
        "jain_load_index": jain,
    }


def standardise_transitions(path: Path, method: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["method"] = method
    if "algorithm" not in frame:
        frame["algorithm"] = method
    aliases = {
        "reward_individual": "individual_reward",
        "transition_time": "transition_timestamp",
    }
    for source, target in aliases.items():
        if target not in frame and source in frame:
            frame[target] = frame[source]
    if "timestamp" not in frame and "transition_timestamp" in frame:
        frame["timestamp"] = frame["transition_timestamp"]
    if "time_idx" not in frame and "transition_time_idx" in frame:
        frame["time_idx"] = frame["transition_time_idx"]
    if "serving_after" not in frame and "serving_sat" in frame:
        frame["serving_after"] = frame["serving_sat"]
    if "serving_sat" not in frame and "serving_after" in frame:
        frame["serving_sat"] = frame["serving_after"]
    if "execution_reason" not in frame and "execution_failure_reason" in frame:
        frame["execution_reason"] = frame["execution_failure_reason"]
    for column in EVENT_COLUMNS:
        if column not in frame:
            frame[column] = 0
        frame[column] = numeric(frame[column]).astype(int)
    frame["connected"] = (
        is_present(frame["serving_sat"]) & frame["outage"].eq(0)
    ).astype(int)
    frame["serving_esbps_effective"] = numeric(frame["serving_esbps"]).where(
        frame["connected"].eq(1), 0.0
    )
    return frame


def aggregate_steps(transitions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (method, time_idx), group in transitions.groupby(["method", "time_idx"], sort=True):
        connected = group["connected"].eq(1)
        row: dict[str, Any] = {
            "method": method,
            "time_idx": time_idx,
            "timestamp": group["timestamp"].iloc[0],
            "n_ues": int(len(group)),
            "connected_ues": int(connected.sum()),
            "service_availability": float(connected.mean()),
            "reward_mean": float(numeric(group["reward_returned"]).mean()),
            "serving_esbps_mean_all": float(group["serving_esbps_effective"].mean()),
            "serving_esbps_mean_connected": float(
                numeric(group.loc[connected, "serving_esbps"]).mean()
            ) if connected.any() else 0.0,
            "prepared_ues": int(is_present(group["prepared_target"]).sum())
            if "prepared_target" in group else 0,
            "serving_satellites": int(group.loc[connected, "serving_sat"].nunique()),
        }
        for event in EVENT_COLUMNS:
            row[f"{event}_count"] = int(group[event].sum())
        if "sat_load" in group:
            row.update(load_balance_metrics(group["sat_load"].iloc[0]))
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_per_ue(transitions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (method, agent), group in transitions.groupby(["method", "agent"], sort=True):
        connected = group["connected"].eq(1)
        row: dict[str, Any] = {
            "method": method,
            "agent": agent,
            "ue_steps": int(len(group)),
            "connected_steps": int(connected.sum()),
            "service_availability": float(connected.mean()),
            "reward_mean": float(numeric(group["reward_returned"]).mean()),
            "serving_esbps_mean_all": float(group["serving_esbps_effective"].mean()),
            "serving_esbps_mean_connected": float(
                numeric(group.loc[connected, "serving_esbps"]).mean()
            ) if connected.any() else 0.0,
        }
        for event in EVENT_COLUMNS:
            row[f"{event}_count"] = int(group[event].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_summary(transitions: pd.DataFrame, steps: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, group in transitions.groupby("method", sort=True):
        method_steps = steps.loc[steps["method"].eq(method)]
        attempts = int(group["cho_execution_attempt"].sum())
        successes = int(group["cho_success"].sum())
        row: dict[str, Any] = {
            "method": method,
            "timestamps": int(group["time_idx"].nunique()),
            "n_ues": int(group["agent"].nunique()),
            "ue_steps": int(len(group)),
            "service_availability": float(group["connected"].mean()),
            "serving_esbps_mean_all": float(group["serving_esbps_effective"].mean()),
            "serving_esbps_mean_connected": float(
                numeric(group.loc[group["connected"].eq(1), "serving_esbps"]).mean()
            ),
            "reward_mean_per_ue_step": float(numeric(group["reward_returned"]).mean()),
            "cho_success_rate": float(successes / attempts) if attempts else np.nan,
            "jain_load_index_mean": float(numeric(method_steps["jain_load_index"]).mean())
            if "jain_load_index" in method_steps else np.nan,
            "sat_load_max": float(numeric(method_steps["sat_load_max"]).max())
            if "sat_load_max" in method_steps else np.nan,
        }
        for event in EVENT_COLUMNS:
            row[f"{event}_count"] = int(group[event].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def require_columns(frame: pd.DataFrame, columns: Iterable[str]) -> None:
    missing = [column for column in columns if column not in frame]
    if missing:
        raise ValueError(f"Evaluation CSV is missing required columns: {missing}")


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    run_root = args.run_root.expanduser().resolve()
    dataset = args.dataset.expanduser().resolve()
    output = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else run_root / "evaluation"
    )
    output.mkdir(parents=True, exist_ok=True)
    if not dataset.exists():
        raise FileNotFoundError(dataset)

    qmix_checkpoint = (
        args.qmix_checkpoint.expanduser().resolve()
        if args.qmix_checkpoint
        else latest_qmix_checkpoint(run_root / "epymarl/models")
    )
    # EPyMARL's load_step=0 searches numeric children below checkpoint_path.
    if (qmix_checkpoint / "agent.th").exists() and qmix_checkpoint.name.isdigit():
        qmix_checkpoint = qmix_checkpoint.parent
    ppo_checkpoint = (
        args.ppo_checkpoint.expanduser().resolve()
        if args.ppo_checkpoint
        else run_root / "rllib/proposed/seed_0/checkpoints/final"
    )
    ppo_paper_checkpoint = (
        args.ppo_paper_checkpoint.expanduser().resolve()
        if args.ppo_paper_checkpoint
        else run_root / "rllib/paper/seed_0/checkpoints/final"
    )
    qmix_dir = output / "qmix_paper"
    ppo_dir = output / "ppo_proposed"
    ppo_paper_dir = output / "ppo_paper"
    qmix_trace = qmix_dir / "transitions.csv"
    qmix_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_qmix:
        env = os.environ.copy()
        env.update(
            {
                "EVALUATION_TRACE_PATH": str(qmix_trace),
                "EVALUATION_TRACE_LABEL": "qmix_paper",
                "USE_CUDA": "True" if args.qmix_cuda else "False",
            }
        )
        run_command(
            [
                "bash",
                str(project_root / "scripts/epymarl/evaluate_qmix_paper.sh"),
                str(qmix_checkpoint),
                str(dataset),
                "1",
            ],
            env=env,
        )

    if not args.skip_ppo:
        run_command(
            [
                str(project_root / ".rl_env/bin/python"),
                "-m",
                "scripts.rllib.evaluate_ppo_multiagent",
                "--case",
                "proposed",
                "--checkpoint",
                str(ppo_checkpoint),
                "--env-config-json",
                str(run_root / "rllib/proposed/seed_0/env_config.json"),
                "--measurement",
                str(dataset),
                "--output-dir",
                str(ppo_dir),
                "--seed",
                str(args.seed),
                "--num-gpus",
                str(args.ppo_gpus),
            ]
        )

    if not args.skip_ppo_paper:
        run_command(
            [
                str(project_root / ".rl_env/bin/python"),
                "-m",
                "scripts.rllib.evaluate_ppo_multiagent",
                "--case",
                "paper",
                "--checkpoint",
                str(ppo_paper_checkpoint),
                "--env-config-json",
                str(run_root / "rllib/paper/seed_0/env_config.json"),
                "--measurement",
                str(dataset),
                "--output-dir",
                str(ppo_paper_dir),
                "--seed",
                str(args.seed),
                "--num-gpus",
                str(args.ppo_gpus),
            ]
        )

    frames = []
    if qmix_trace.exists():
        frames.append(standardise_transitions(qmix_trace, "qmix_paper"))
    ppo_trace = ppo_dir / "transitions.csv"
    if ppo_trace.exists():
        frames.append(standardise_transitions(ppo_trace, "ppo_proposed"))
    ppo_paper_trace = ppo_paper_dir / "transitions.csv"
    if ppo_paper_trace.exists():
        frames.append(standardise_transitions(ppo_paper_trace, "ppo_paper"))
    if not frames:
        raise RuntimeError("No agent transition CSV was produced")

    transitions = pd.concat(frames, ignore_index=True, sort=False)
    require_columns(
        transitions,
        ("method", "agent", "time_idx", "timestamp", "reward_returned", "serving_esbps"),
    )
    steps = aggregate_steps(transitions)
    per_ue = aggregate_per_ue(transitions)
    summary = aggregate_summary(transitions, steps)

    combined = output / "combined"
    combined.mkdir(parents=True, exist_ok=True)
    transitions.to_csv(combined / "transitions.csv", index=False)
    steps.to_csv(combined / "steps.csv", index=False)
    per_ue.to_csv(combined / "per_ue.csv", index=False)
    summary.to_csv(combined / "summary.csv", index=False)
    metadata = {
        "dataset": str(dataset),
        "seed": args.seed,
        "deterministic": True,
        "qmix_checkpoint": str(qmix_checkpoint),
        "ppo_checkpoint": str(ppo_checkpoint),
        "ppo_paper_checkpoint": str(ppo_paper_checkpoint),
        "methods": sorted(transitions["method"].unique().tolist()),
    }
    (combined / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print(f"combined_results={combined}")


if __name__ == "__main__":
    main()
