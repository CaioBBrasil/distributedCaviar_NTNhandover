#!/usr/bin/env python3
"""Evaluate RLlib PPO ILCHO checkpoints, including sweep folders.

This script keeps the original single-checkpoint behaviour and adds a sweep
mode for folders produced by run_ppo_sweep.sh, typically:

    results/rllib_ppo_sweeps/<run_name>/<case>/seed_<seed>/

For each discovered training run, it can evaluate:
  - the final checkpoint;
  - the latest iteration checkpoint;
  - the checkpoint closest to the best training return/metric.

Outputs per evaluated checkpoint:
  - transitions.csv
  - steps.csv
  - per_ue.csv
  - summary.json
  - metadata.json
  - eval_env_config.json

Examples
--------
Single checkpoint evaluation:

python evaluate_ppo_sweeps.py \
  --case proposed \
  --checkpoint results/rllib_ppo/proposed/seed_0/checkpoints/final \
  --env-config-json results/rllib_ppo/proposed/seed_0/env_config.json \
  --measurement Dataset/new_dataset_merged/output_Satpathloss.json \
  --output-dir results/evaluation/ppo_proposed_seed0

Evaluate all sweep runs using the best training return:

python evaluate_ppo_sweeps.py \
  --eval-sweeps \
  --sweep-root results/rllib_ppo_sweeps \
  --output-root results/evaluation/rllib_ppo_sweeps \
  --checkpoint-selection best \
  --best-metric episode_return_mean \
  --measurement Dataset/new_dataset_merged/output_Satpathloss.json
"""
from __future__ import annotations

import argparse
import json
import re
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import ray
from gymnasium import spaces
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.models import ModelCatalog
from ray.rllib.policy.policy import PolicySpec
from ray.tune.registry import register_env

from ilcho_env.paper.config import default_env_config as paper_default_env_config
from ilcho_env.paper.config import get_case_profile as get_paper_profile
from ilcho_env.paper.rllib_env import PaperRLLibMultiAgentEnv
from ilcho_env.proposed.config import CASE_PROFILES
from ilcho_env.proposed.config import default_env_config as proposed_default_env_config
from ilcho_env.proposed.config import get_case_profile as get_proposed_profile
from ilcho_env.proposed.rllib_env import RLLibILCHOMultiAgentEnv
from ilcho_env.proposed.rllib_model import TorchMaskedMLP


ENV_NAME = "ilcho_multiagent_eval_sweep_v1"
POLICY_ID = "shared_ppo"

EVENT_KEYS = (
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

REWARD_COMPONENT_KEYS = (
    "total",
    "service",
    "q_before",
    "q_after",
    "delta_q",
    "effective_ho_gain",
    "ho_gain",
    "ho_cost",
    "rescue",
    "rescue_bonus",
    "hof_cost",
    "outage_cost",
    "invalid_action_cost",
    # Legacy keys retained for old checkpoints/results.
    "reward_total",
    "q_serving",
    "q_prepared",
    "ho_gain",
    "es_before",
    "es_after",
    "es_prepared",
    "delta_es_prepared",
    "service_term",
    "prep_term",
    "ho_gain_term",
    "ho_cost_term",
    "hof_cost_term",
    "outage_cost_term",
    "invalid_cost_term",
)

ALL_CASES = (*CASE_PROFILES, "paper")
_REGISTERED_CASES: set[str] = set()


def case_components(case: str):
    if case == "paper":
        return get_paper_profile("paper"), paper_default_env_config("paper"), PaperRLLibMultiAgentEnv
    return get_proposed_profile(case), proposed_default_env_config(case), RLLibILCHOMultiAgentEnv


@dataclass
class CheckpointChoice:
    checkpoint: Path
    selection: str
    metric: Optional[str] = None
    metric_mode: Optional[str] = None
    best_iteration: Optional[int] = None
    best_metric_value: Optional[float] = None
    checkpoint_iteration: Optional[int] = None
    reason: str = ""


@dataclass
class SweepRun:
    run_name: str
    train_dir: Path
    case: str
    seed: int
    env_config_json: Path
    choice: CheckpointChoice
    dataset_name: Optional[str] = None
    dataset_id: Optional[int] = None
    dataset_dir: Optional[Path] = None


# ---------------------------------------------------------------------
# JSON / numeric helpers
# ---------------------------------------------------------------------

def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if np.isfinite(value) else default


def _flatten_reward_components(prefix: str, components: Any) -> Dict[str, Any]:
    if not isinstance(components, dict):
        return {f"{prefix}{key}": np.nan for key in REWARD_COMPONENT_KEYS}
    return {f"{prefix}{key}": components.get(key, np.nan) for key in REWARD_COMPONENT_KEYS}


def _safe_name(value: str) -> str:
    value = str(value).strip().replace(" ", "_")
    value = re.sub(r"[^A-Za-z0-9_.=-]+", "_", value)
    return value.strip("_") or "run"


# ---------------------------------------------------------------------
# Report writing
# ---------------------------------------------------------------------

def normalise_transition(
    info: Dict[str, Any],
    *,
    algorithm: str,
    case: str,
    action: Any,
    reward_returned: float,
) -> Dict[str, Any]:
    """Convert one agent info dict into a flat CSV-friendly row."""
    row = {
        "algorithm": algorithm,
        "case": case,
        "agent": info.get("agent"),
        "time_idx": info.get("transition_time_idx", info.get("time_idx")),
        "timestamp": info.get("transition_time", info.get("decision_time")),
        "decision_time_idx": info.get("decision_time_idx"),
        "decision_timestamp": info.get("decision_timestamp", info.get("decision_time")),
        "transition_time_idx": info.get("transition_time_idx"),
        "transition_timestamp": info.get("transition_time"),
        "action": _json_safe(action),
        "raw_action_env": info.get("raw_action"),
        "quantized_action_env": info.get("quantized_action"),
        "action_mode": info.get("action_mode"),
        "action_space_type": info.get("action_space_type"),
        "reward_returned": reward_returned,
        "individual_reward": info.get("individual_reward", info.get("reward_individual")),
        "global_reward": info.get("global_reward"),
        "serving_before": info.get("serving_before"),
        "serving_after": info.get("serving_after", info.get("serving_sat")),
        "prepared_before": info.get("prepared_before"),
        "serving_sat": info.get("serving_sat"),
        "prepared_target": info.get("prepared_target"),
        "selected_target": info.get("selected_target"),
        "execution_type": info.get("execution_type"),
        "execution_result": info.get("execution_result"),
        "execution_reason": info.get("execution_reason", info.get("execution_failure_reason")),
        "execution_failure_reason": info.get("execution_failure_reason"),
        "d_target_m": info.get("d_target_m"),
        "d_serving_m": info.get("d_serving_m"),
        "serving_esbps": info.get("serving_esbps"),
        "serving_rvt_s": info.get("serving_rvt_s"),
        "serving_elevation_deg": info.get("serving_elevation_deg"),
        "serving_distance_m": info.get("serving_distance_m"),
        "serving_load_ratio": info.get("serving_load_ratio"),
        "action_mask": json.dumps(_json_safe(info.get("action_mask")), separators=(",", ":")),
        "sat_load": json.dumps(_json_safe(info.get("sat_load", {})), separators=(",", ":")),
        **_flatten_reward_components("reward_component_", info.get("reward_components")),
    }
    for key in EVENT_KEYS:
        row[key] = int(bool(info.get(key, False)))
    return row


def write_reports(rows: List[Dict[str, Any]], output_dir: str | Path, metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Write transitions/step/per-UE reports and return an aggregate summary."""
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    transitions_df = pd.DataFrame(rows)
    if transitions_df.empty:
        raise RuntimeError("No transitions were collected during evaluation")

    for key in EVENT_KEYS:
        if key not in transitions_df.columns:
            transitions_df[key] = 0

    transitions_df.to_csv(output_dir / "transitions.csv", index=False)

    connected = transitions_df["serving_sat"].notna() & transitions_df["outage"].astype(int).eq(0)
    connected_es = pd.to_numeric(transitions_df.loc[connected, "serving_esbps"], errors="coerce")
    all_es = pd.to_numeric(transitions_df["serving_esbps"], errors="coerce").fillna(0.0).where(connected, 0.0)

    step_group = transitions_df.groupby("time_idx", dropna=False)
    step_rows: List[Dict[str, Any]] = []
    for time_idx, group in step_group:
        group_connected = group["serving_sat"].notna() & group["outage"].astype(int).eq(0)
        group_connected_es = pd.to_numeric(group.loc[group_connected, "serving_esbps"], errors="coerce")
        group_all_es = pd.to_numeric(group["serving_esbps"], errors="coerce").fillna(0.0).where(group_connected, 0.0)
        step_row = {
            "time_idx": time_idx,
            "timestamp": group["timestamp"].iloc[0] if "timestamp" in group else None,
            "reward_mean": float(pd.to_numeric(group["reward_returned"], errors="coerce").mean()),
            "connected_ues": int(group_connected.sum()),
            "connected_fraction": float(group_connected.mean()),
            "service_availability": float(group_connected.mean()),
            "serving_esbps_mean_all": float(group_all_es.mean()),
            "serving_esbps_mean_connected": float(group_connected_es.mean()) if len(group_connected_es) else 0.0,
        }
        for key in EVENT_KEYS:
            step_row[f"{key}_count"] = int(pd.to_numeric(group[key], errors="coerce").fillna(0).sum())
        step_rows.append(step_row)
    steps_df = pd.DataFrame(step_rows)
    steps_df.to_csv(output_dir / "steps.csv", index=False)

    per_ue_rows: List[Dict[str, Any]] = []
    for agent, group in transitions_df.groupby("agent"):
        group_connected = group["serving_sat"].notna() & group["outage"].astype(int).eq(0)
        group_connected_es = pd.to_numeric(group.loc[group_connected, "serving_esbps"], errors="coerce")
        group_all_es = pd.to_numeric(group["serving_esbps"], errors="coerce").fillna(0.0).where(group_connected, 0.0)
        ue_row = {
            "agent": agent,
            "ue_steps": int(len(group)),
            "connected_steps": int(group_connected.sum()),
            "connected_fraction": float(group_connected.mean()),
            "service_availability": float(group_connected.mean()),
            "serving_esbps_mean_all": float(group_all_es.mean()),
            "serving_esbps_mean_connected": float(group_connected_es.mean()) if len(group_connected_es) else 0.0,
        }
        for key in EVENT_KEYS:
            ue_row[f"{key}_count"] = int(pd.to_numeric(group[key], errors="coerce").fillna(0).sum())
        per_ue_rows.append(ue_row)
    per_ue_df = pd.DataFrame(per_ue_rows)
    per_ue_df.to_csv(output_dir / "per_ue.csv", index=False)

    totals = {key: int(pd.to_numeric(transitions_df[key], errors="coerce").fillna(0).sum()) for key in EVENT_KEYS}
    reward_return = pd.to_numeric(transitions_df["reward_returned"], errors="coerce")

    summary = {
        **metadata,
        "steps": int(transitions_df["time_idx"].nunique()),
        "n_agents": int(transitions_df["agent"].nunique()),
        "ue_steps": int(len(transitions_df)),
        "episode_return_agent_sum": float(reward_return.sum()),
        "episode_return_env_mean_per_step": float(steps_df["reward_mean"].sum()),
        "avg_reward_per_ue_step": float(reward_return.mean()),
        "connected_fraction": float(connected.mean()),
        "service_availability": float(connected.mean()),
        "serving_esbps_mean_all_ue_steps": float(all_es.mean()),
        "serving_esbps_mean_connected": float(connected_es.mean()) if len(connected_es) else 0.0,
        "cho_success_rate": float(totals["cho_success"] / totals["cho_execution_attempt"]) if totals["cho_execution_attempt"] else None,
        **{f"{key}_count": value for key, value in totals.items()},
    }

    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=_json_safe)
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False, default=_json_safe)
    return summary


# ---------------------------------------------------------------------
# Training-metrics and checkpoint selection
# ---------------------------------------------------------------------

def _load_training_metrics(train_dir: Path) -> pd.DataFrame:
    csv_path = train_dir / "training_metrics.csv"
    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path)
            if not df.empty:
                return df
        except Exception:
            pass

    jsonl_path = train_dir / "training_results.jsonl"
    rows: List[Dict[str, Any]] = []
    if jsonl_path.exists():
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return pd.DataFrame(rows)


def _iteration_from_checkpoint_name(path: Path) -> Optional[int]:
    match = re.search(r"iteration_(\d+)$", path.name)
    if not match:
        return None
    return int(match.group(1))


def _available_iteration_checkpoints(train_dir: Path) -> Dict[int, Path]:
    checkpoints_dir = train_dir / "checkpoints"
    output: Dict[int, Path] = {}
    if not checkpoints_dir.exists():
        return output
    for path in checkpoints_dir.iterdir():
        if not path.exists():
            continue
        iteration = _iteration_from_checkpoint_name(path)
        if iteration is not None:
            output[iteration] = path
    return dict(sorted(output.items()))


def _latest_checkpoint(train_dir: Path) -> Optional[CheckpointChoice]:
    checkpoints = _available_iteration_checkpoints(train_dir)
    if checkpoints:
        iteration = max(checkpoints)
        return CheckpointChoice(
            checkpoint=checkpoints[iteration],
            selection="latest",
            checkpoint_iteration=iteration,
            reason="latest iteration checkpoint",
        )
    final = train_dir / "checkpoints" / "final"
    if final.exists():
        return CheckpointChoice(checkpoint=final, selection="final", reason="final checkpoint fallback")
    return None


def _final_checkpoint(train_dir: Path) -> Optional[CheckpointChoice]:
    final = train_dir / "checkpoints" / "final"
    if final.exists():
        return CheckpointChoice(checkpoint=final, selection="final", reason="final checkpoint")
    return _latest_checkpoint(train_dir)


def _choose_checkpoint_for_iteration(train_dir: Path, best_iteration: int) -> Optional[Tuple[Path, Optional[int], str]]:
    checkpoints = _available_iteration_checkpoints(train_dir)
    if not checkpoints:
        final = train_dir / "checkpoints" / "final"
        if final.exists():
            return final, None, "no iteration checkpoint found; using final"
        return None

    if best_iteration in checkpoints:
        return checkpoints[best_iteration], best_iteration, "exact checkpoint for best iteration"

    previous = [it for it in checkpoints if it <= best_iteration]
    if previous:
        chosen_it = max(previous)
        return checkpoints[chosen_it], chosen_it, "nearest previous checkpoint to best iteration"

    chosen_it = min(checkpoints)
    return checkpoints[chosen_it], chosen_it, "nearest available checkpoint after best iteration"


def select_checkpoint(
    train_dir: Path,
    selection: str,
    best_metric: str = "episode_return_mean",
    metric_mode: str = "max",
) -> Optional[CheckpointChoice]:
    selection = selection.lower()
    metric_mode = metric_mode.lower()
    if selection == "final":
        return _final_checkpoint(train_dir)
    if selection in {"latest", "last"}:
        return _latest_checkpoint(train_dir)

    if selection not in {"best", "best_or_final"}:
        raise ValueError(f"Unknown checkpoint selection: {selection}")

    df = _load_training_metrics(train_dir)
    if df.empty or best_metric not in df.columns or "training_iteration" not in df.columns:
        fallback = _final_checkpoint(train_dir) if selection == "best_or_final" else _latest_checkpoint(train_dir)
        if fallback is not None:
            fallback.selection = selection
            fallback.metric = best_metric
            fallback.metric_mode = metric_mode
            fallback.reason = "training metric unavailable; using fallback checkpoint"
        return fallback

    metric_values = pd.to_numeric(df[best_metric], errors="coerce")
    iteration_values = pd.to_numeric(df["training_iteration"], errors="coerce")
    valid = metric_values.notna() & iteration_values.notna()
    if not valid.any():
        fallback = _final_checkpoint(train_dir) if selection == "best_or_final" else _latest_checkpoint(train_dir)
        if fallback is not None:
            fallback.selection = selection
            fallback.metric = best_metric
            fallback.metric_mode = metric_mode
            fallback.reason = "training metric has no finite values; using fallback checkpoint"
        return fallback

    usable = df.loc[valid].copy()
    usable["_metric"] = metric_values.loc[valid].astype(float)
    usable["_iteration"] = iteration_values.loc[valid].astype(int)
    idx = usable["_metric"].idxmax() if metric_mode == "max" else usable["_metric"].idxmin()
    best_iteration = int(usable.loc[idx, "_iteration"])
    best_value = float(usable.loc[idx, "_metric"])

    chosen = _choose_checkpoint_for_iteration(train_dir, best_iteration)
    if chosen is None:
        return None
    checkpoint, checkpoint_iteration, reason = chosen
    return CheckpointChoice(
        checkpoint=checkpoint,
        selection=selection,
        metric=best_metric,
        metric_mode=metric_mode,
        best_iteration=best_iteration,
        best_metric_value=best_value,
        checkpoint_iteration=checkpoint_iteration,
        reason=reason,
    )


# ---------------------------------------------------------------------
# Sweep discovery
# ---------------------------------------------------------------------

def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def _parse_seed_from_path(path: Path, env_config: Dict[str, Any]) -> int:
    for part in reversed(path.parts):
        match = re.fullmatch(r"seed_(\d+)", part)
        if match:
            return int(match.group(1))
    value = env_config.get("seed", 0)
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _case_from_path(path: Path, env_config: Dict[str, Any]) -> Optional[str]:
    case = env_config.get("case")
    if isinstance(case, str) and case in ALL_CASES:
        return case
    for part in reversed(path.parts):
        if part in ALL_CASES:
            return part
    return None


def _infer_dataset_from_run(run_name: str, rel_path: Path, args: argparse.Namespace) -> Tuple[Optional[str], Optional[int], Optional[Path]]:
    """Infer dataset folder from sweep names such as resultsns3_80_proposed_safe.

    The multi-dataset sweep names runs as:
        resultsns3_20_<case_name>
        resultsns3_40_<case_name>
        ...

    This helper extracts the `resultsns3_X` prefix and maps it to
    <dataset_root>/resultsns3_X. If no dataset name is found, it returns
    (None, None, None), allowing the saved env_config.json paths to be used.
    """
    if getattr(args, "disable_dataset_inference", False):
        return None, None, None

    pattern = getattr(args, "dataset_name_regex", None) or r"(resultsns3_(\d+))"
    search_text = f"{run_name}/{rel_path}"
    match = re.search(pattern, search_text)
    if not match:
        return None, None, None

    dataset_name = match.group(1)
    dataset_id: Optional[int] = None
    # Prefer group 2 when the default regex is used. Fallback to the first
    # integer contained in the dataset name.
    if len(match.groups()) >= 2:
        try:
            dataset_id = int(match.group(2))
        except (TypeError, ValueError):
            dataset_id = None
    if dataset_id is None:
        id_match = re.search(r"(\d+)", dataset_name)
        if id_match:
            dataset_id = int(id_match.group(1))

    dataset_filter = getattr(args, "dataset_filter", None)
    if dataset_filter:
        if not re.search(dataset_filter, dataset_name) and not (dataset_id is not None and re.search(dataset_filter, str(dataset_id))):
            return None, None, None

    dataset_root = getattr(args, "dataset_root", None)
    if not dataset_root:
        return dataset_name, dataset_id, None

    dataset_dir = Path(dataset_root).expanduser().resolve() / dataset_name
    return dataset_name, dataset_id, dataset_dir


def _dataset_paths(dataset_dir: Optional[Path]) -> Dict[str, Path]:
    if dataset_dir is None:
        return {}
    return {
        "measurement_path": dataset_dir / "output_Satpathloss.json",
        "sat_position_path": dataset_dir / "output_sat_positions.json",
        "ue_position_path": dataset_dir / "output_ue_positions.json",
    }


def _validate_dataset_paths(dataset_dir: Optional[Path], *, use_position_logs: bool) -> None:
    if dataset_dir is None:
        return
    paths = _dataset_paths(dataset_dir)
    required = [paths["measurement_path"]]
    if use_position_logs:
        required.extend([paths["sat_position_path"], paths["ue_position_path"]])
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Dataset inferred from sweep name, but required file(s) were not found:\n  "
            + "\n  ".join(missing)
        )


def discover_sweep_runs(args: argparse.Namespace) -> List[SweepRun]:
    root = Path(args.sweep_root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Sweep root not found: {root}")

    run_filter = re.compile(args.run_filter) if args.run_filter else None
    allowed_cases = set(args.cases or [])
    env_configs = sorted(root.rglob("env_config.json"))
    runs: List[SweepRun] = []

    for env_config_json in env_configs:
        train_dir = env_config_json.parent
        try:
            rel = train_dir.relative_to(root)
        except ValueError:
            rel = train_dir
        run_name = str(rel.parts[0]) if rel.parts else train_dir.name
        dataset_name, dataset_id, dataset_dir = _infer_dataset_from_run(run_name, Path(str(rel)), args)

        # If --dataset-filter was supplied, only runs whose name/path contains
        # a recognized dataset matching that filter should be evaluated.
        if args.dataset_filter and dataset_name is None:
            continue

        if run_filter and not run_filter.search(str(rel)) and not run_filter.search(run_name):
            continue

        try:
            env_config = _load_json(env_config_json)
        except Exception as error:
            print(f"[skip] Could not read {env_config_json}: {error}")
            continue

        case = _case_from_path(train_dir, env_config)
        if case is None:
            print(f"[skip] Could not infer case for {train_dir}")
            continue
        if allowed_cases and case not in allowed_cases:
            continue

        seed = _parse_seed_from_path(train_dir, env_config)
        choice = select_checkpoint(
            train_dir=train_dir,
            selection=args.checkpoint_selection,
            best_metric=args.best_metric,
            metric_mode=args.metric_mode,
        )
        if choice is None or not choice.checkpoint.exists():
            print(f"[skip] No checkpoint found for {train_dir}")
            continue

        runs.append(
            SweepRun(
                run_name=run_name,
                train_dir=train_dir,
                case=case,
                seed=seed,
                env_config_json=env_config_json,
                choice=choice,
                dataset_name=dataset_name,
                dataset_id=dataset_id,
                dataset_dir=dataset_dir,
            )
        )

    if args.max_runs is not None:
        runs = runs[: max(0, int(args.max_runs))]

    return runs


# ---------------------------------------------------------------------
# Environment / Algorithm builders
# ---------------------------------------------------------------------

def ensure_registered(case: str, env_class) -> str:
    env_name = f"{ENV_NAME}_{case}"
    if case not in _REGISTERED_CASES:
        register_env(env_name, lambda cfg: env_class(dict(cfg)))
        _REGISTERED_CASES.add(case)
    try:
        ModelCatalog.register_custom_model("ilcho_masked_mlp", TorchMaskedMLP)
    except Exception as error:
        if "already registered" not in str(error).lower():
            raise
    return env_name


def _load_env_config_from_json(path: Optional[str | Path]) -> Dict[str, Any]:
    if not path:
        return {}
    path_obj = Path(path).expanduser().resolve()
    if not path_obj.exists():
        raise FileNotFoundError(f"env_config_json not found: {path_obj}")
    return _load_json(path_obj)


def build_env_config(
    args: argparse.Namespace,
    *,
    case: str,
    env_config_json: Optional[str | Path] = None,
    dataset_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    profile, env_config, _ = case_components(case)
    env_config.update(_load_env_config_from_json(env_config_json))

    # Only override paths when explicitly supplied. In sweep mode, this lets the
    # saved env_config.json remain self-contained if the user does not pass paths.
    update: Dict[str, Any] = {
        "case": case,
        "use_position_logs": bool(args.use_position_logs),
        "validate_invariants": bool(args.validate_invariants),
        "copy_df": bool(args.copy_df),
        "cut_candidates_in_loader": bool(args.cut_candidates_in_loader),
        "verbose_filter": bool(args.verbose_filter),
        "debug_mode": False,
        "debug_log_path": None,
        "keep_debug_events": False,
        "debug_raise_on_invariant_error": bool(args.validate_invariants),
        "use_continuous_actions": profile.use_continuous_actions,
    }

    # Dataset path precedence:
    #   1. In sweep mode, when the run name encodes a dataset (e.g.,
    #      resultsns3_80_proposed_safe), prefer <dataset_root>/resultsns3_80.
    #      This prevents accidentally evaluating all runs on a single dataset.
    #   2. In single-checkpoint mode, or when --force-measurement-override is
    #      supplied, use the explicit --measurement/--sat-positions/--ue-positions.
    #   3. Otherwise, keep paths saved inside env_config.json.
    use_dataset_dir = dataset_dir is not None and not bool(getattr(args, "force_measurement_override", False))
    if use_dataset_dir:
        _validate_dataset_paths(dataset_dir, use_position_logs=bool(args.use_position_logs))
        paths = _dataset_paths(dataset_dir)
        update["measurement_path"] = str(paths["measurement_path"])
        if args.use_position_logs:
            update["sat_position_path"] = str(paths["sat_position_path"])
            update["ue_position_path"] = str(paths["ue_position_path"])
        else:
            update["sat_position_path"] = None
            update["ue_position_path"] = None
    else:
        if args.measurement is not None:
            update["measurement_path"] = str(args.measurement)
        if args.use_position_logs:
            if args.sat_positions is not None:
                update["sat_position_path"] = str(args.sat_positions)
            if args.ue_positions is not None:
                update["ue_position_path"] = str(args.ue_positions)
        else:
            update["sat_position_path"] = None
            update["ue_position_path"] = None

    for key, value in (
        ("n_candidates", args.n_candidates),
        ("max_channels_per_sat", args.max_channels_per_sat),
        ("distance_offset_m", args.distance_offset_m),
        ("min_elevation_deg", args.min_elevation_deg),
        ("candidate_order", args.candidate_order),
    ):
        if value is not None:
            update[key] = value

    env_config.update(update)

    for arg_name in (
        "es_reward_weight",
        "prep_reward_weight",
        "ho_gain_weight",
        "ho_cost",
        "hof_cost",
        "outage_cost",
        "invalid_action_cost",
        "prep_sigmoid_scale",
    ):
        value = getattr(args, arg_name)
        if value is not None:
            env_config[arg_name] = value

    if not env_config.get("measurement_path"):
        raise ValueError(
            "measurement_path is missing. Pass --measurement or use an env_config.json "
            "that contains measurement_path."
        )

    return env_config


def build_algorithm(args: argparse.Namespace, case: str, env_config: Dict[str, Any]):
    profile, _, env_class = case_components(case)
    env_name = ensure_registered(case, env_class)

    probe = env_class(env_config)
    first_agent = probe.possible_agents[0]
    obs_space = probe.get_observation_space(first_agent)
    action_space = probe.get_action_space(first_agent)
    probe.close()

    model = {
        "fcnet_hiddens": list(args.hidden_sizes),
        "fcnet_activation": "tanh",
    }
    if profile.use_action_mask:
        model["custom_model"] = "ilcho_masked_mlp"

    config = (
        PPOConfig()
        .api_stack(
            enable_rl_module_and_learner=False,
            enable_env_runner_and_connector_v2=False,
        )
        .environment(env=env_name, env_config=env_config)
        .framework("torch")
        .env_runners(
            num_env_runners=0,
            rollout_fragment_length=128,
            batch_mode="truncate_episodes",
        )
        .training(
            gamma=args.gamma,
            lambda_=args.lambda_,
            lr=args.lr,
            train_batch_size=args.train_batch_size,
            minibatch_size=args.minibatch_size,
            num_epochs=args.num_epochs,
            entropy_coeff=args.entropy_coeff,
            clip_param=args.clip_param,
            vf_clip_param=args.vf_clip_param,
            model=model,
        )
        .multi_agent(
            policies={
                POLICY_ID: PolicySpec(
                    observation_space=obs_space,
                    action_space=action_space,
                )
            },
            policy_mapping_fn=lambda agent_id, *a, **k: POLICY_ID,
            count_steps_by="env_steps",
        )
        .resources(num_gpus=args.num_gpus)
        .debugging(seed=args.seed, log_level="WARN")
    )
    return config.build(), action_space


def _extract_action(result: Any, action_space: spaces.Space) -> Any:
    """Return a step-compatible action for both Discrete and Box policies."""
    if isinstance(result, tuple):
        result = result[0]
    if isinstance(action_space, spaces.Discrete):
        arr = np.asarray(result).reshape(-1)
        if arr.size != 1:
            raise ValueError(f"Expected scalar discrete action, received {result!r}")
        return int(arr[0])
    if isinstance(action_space, spaces.Box):
        arr = np.asarray(result, dtype=action_space.dtype).reshape(action_space.shape)
        return arr
    return result


# ---------------------------------------------------------------------
# Evaluation runner
# ---------------------------------------------------------------------

def evaluate_checkpoint(
    args: argparse.Namespace,
    *,
    case: str,
    checkpoint: Path,
    output_dir: Path,
    env_config_json: Optional[Path] = None,
    seed: Optional[int] = None,
    dataset_dir: Optional[Path] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    eval_seed = int(args.seed if seed is None else seed)
    env_config = build_env_config(args, case=case, env_config_json=env_config_json, dataset_dir=dataset_dir)
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "eval_env_config.json").open("w", encoding="utf-8") as f:
        json.dump(env_config, f, indent=2, ensure_ascii=False, default=_json_safe)

    algo = None
    env = None
    try:
        algo, action_space = build_algorithm(args, case, env_config)
        algo.restore(str(checkpoint))

        _, _, env_class = case_components(case)
        env = env_class(env_config)
        observations, _ = env.reset(seed=eval_seed)

        rows: List[Dict[str, Any]] = []
        done = False
        step = 0
        while not done:
            actions: Dict[str, Any] = {}
            active_agents = list(observations.keys())
            if not active_agents:
                raise RuntimeError("Environment returned no active observations before done")

            for agent in active_agents:
                result = algo.compute_single_action(
                    observations[agent],
                    policy_id=POLICY_ID,
                    explore=False,
                )
                actions[agent] = _extract_action(result, action_space)

            next_observations, rewards, terminations, truncations, infos = env.step(actions)

            for agent in active_agents:
                info = dict(infos.get(agent, {}))
                info["agent"] = agent
                rows.append(
                    normalise_transition(
                        info,
                        algorithm="ppo_rllib",
                        case=case,
                        action=actions[agent],
                        reward_returned=float(rewards.get(agent, 0.0)),
                    )
                )

            step += 1
            done = bool(terminations.get("__all__", False) or truncations.get("__all__", False))
            observations = next_observations

        metadata = {
            "algorithm": "ppo_rllib",
            "case": case,
            "seed": eval_seed,
            "checkpoint": str(checkpoint),
            "env_config_json": str(env_config_json) if env_config_json else None,
            "dataset_dir": str(dataset_dir) if dataset_dir else None,
            "measurement_path": env_config.get("measurement_path"),
            "sat_position_path": env_config.get("sat_position_path"),
            "ue_position_path": env_config.get("ue_position_path"),
            "deterministic": True,
            "explore": False,
            "action_space": str(action_space),
            "use_position_logs": bool(args.use_position_logs),
            "validate_invariants": bool(args.validate_invariants),
            "copy_df": bool(args.copy_df),
            "cut_candidates_in_loader": bool(args.cut_candidates_in_loader),
        }
        if extra_metadata:
            metadata.update(extra_metadata)

        summary = write_reports(rows, output_dir, metadata=metadata)
        print(json.dumps(summary, indent=2, ensure_ascii=False, default=_json_safe))
        return summary
    finally:
        if env is not None:
            env.close()
        if algo is not None:
            algo.stop()


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()

    mode = p.add_argument_group("mode")
    mode.add_argument("--eval-sweeps", action="store_true", help="Evaluate runs discovered under --sweep-root instead of a single checkpoint.")
    mode.add_argument("--sweep-root", default="results/rllib_ppo_sweeps", help="Root folder containing sweep runs.")
    mode.add_argument("--output-root", default="results/evaluation/rllib_ppo_sweeps", help="Output root used in sweep mode.")
    mode.add_argument("--checkpoint-selection", choices=("final", "latest", "last", "best", "best_or_final"), default="best", help="Which checkpoint to evaluate in sweep mode.")
    mode.add_argument("--best-metric", default="episode_return_mean", help="Metric column used by --checkpoint-selection best.")
    mode.add_argument("--metric-mode", choices=("max", "min"), default="max", help="Whether a larger or smaller best metric is better.")
    mode.add_argument("--run-filter", default=None, help="Regex over run name/path to select a subset of sweep runs.")
    mode.add_argument("--cases", nargs="+", choices=sorted(ALL_CASES), default=None, help="Optional case filter in sweep mode.")
    mode.add_argument("--max-runs", type=int, default=None)
    mode.add_argument("--skip-existing", action="store_true", help="Skip evaluation if output_dir/summary.json already exists.")
    mode.add_argument("--continue-on-error", action="store_true", help="Continue sweep evaluation if one run fails.")

    single = p.add_argument_group("single checkpoint mode")
    single.add_argument("--case", choices=sorted(ALL_CASES), default=None)
    single.add_argument("--checkpoint", default=None)
    single.add_argument("--env-config-json", default=None, help="Optional env_config.json saved by train_ppo_multiagent.py")
    single.add_argument("--output-dir", default=None)

    data = p.add_argument_group("dataset / environment")
    data.add_argument("--measurement", default=None, help="Single-dataset override. In multi-dataset sweep mode, inferred dataset paths are preferred unless --force-measurement-override is used.")
    data.add_argument("--sat-positions", default=None)
    data.add_argument("--ue-positions", default=None)
    data.add_argument("--dataset-root", default="Dataset/merged", help="Root containing per-dataset folders such as resultsns3_20, resultsns3_40, ..., resultsns3_100.")
    data.add_argument("--dataset-name-regex", default=r"(resultsns3_(\d+))", help="Regex used to infer the dataset folder name from sweep run names/paths. Group 1 must be the folder name; group 2 may be the numeric UE count.")
    data.add_argument("--dataset-filter", default=None, help="Regex over inferred dataset name/id, e.g. '80|100' or 'resultsns3_100'.")
    data.add_argument("--disable-dataset-inference", action="store_true", help="Do not infer dataset paths from sweep run names; use env_config.json or explicit --measurement instead.")
    data.add_argument("--force-measurement-override", action="store_true", help="Force explicit --measurement/--sat-positions/--ue-positions to override inferred per-dataset paths.")
    data.add_argument("--n-candidates", type=int, default=None)
    data.add_argument("--max-channels-per-sat", type=int, default=None)
    data.add_argument("--distance-offset-m", type=float, default=None)
    data.add_argument("--min-elevation-deg", type=float, default=None)
    data.add_argument("--candidate-order", default=None)
    data.add_argument("--use-position-logs", action="store_true", help="Merge satellite/UE position logs into the dataset. Disabled by default for speed.")
    data.add_argument("--validate-invariants", action="store_true", help="Run expensive environment invariant checks during evaluation.")
    data.add_argument("--copy-df", action="store_true", help="Force the environment to copy the cached DataFrame.")
    data.add_argument("--cut-candidates-in-loader", action="store_true", help="Physically keep only top-N candidates in the loaded DataFrame. Faster, but changes serving/prepared lookup semantics.")
    data.add_argument("--verbose-filter", action="store_true")

    alg = p.add_argument_group("algorithm reconstruction")
    alg.add_argument("--seed", type=int, default=0)
    alg.add_argument("--num-gpus", type=float, default=0.0)
    alg.add_argument("--ray-address", default=None)
    alg.add_argument("--hidden-sizes", type=int, nargs="+", default=[256, 256])
    alg.add_argument("--gamma", type=float, default=0.99)
    alg.add_argument("--lambda", dest="lambda_", type=float, default=0.95)
    alg.add_argument("--lr", type=float, default=3e-4)
    alg.add_argument("--entropy-coeff", type=float, default=0.01)
    alg.add_argument("--train-batch-size", type=int, default=2_000)
    alg.add_argument("--minibatch-size", type=int, default=512)
    alg.add_argument("--num-epochs", type=int, default=10)
    alg.add_argument("--clip-param", type=float, default=0.2)
    alg.add_argument("--vf-clip-param", type=float, default=10.0)

    reward = p.add_argument_group("reward overrides")
    reward.add_argument("--es-reward-weight", type=float, default=None)
    reward.add_argument("--prep-reward-weight", type=float, default=None)
    reward.add_argument("--ho-gain-weight", type=float, default=None)
    reward.add_argument("--ho-cost", type=float, default=None)
    reward.add_argument("--hof-cost", type=float, default=None)
    reward.add_argument("--outage-cost", type=float, default=None)
    reward.add_argument("--invalid-action-cost", type=float, default=None)
    reward.add_argument("--prep-sigmoid-scale", type=float, default=None)
    return p


def _sweep_output_dir(args: argparse.Namespace, run: SweepRun) -> Path:
    selection = _safe_name(run.choice.selection)
    if run.choice.selection in {"best", "best_or_final"}:
        if run.choice.checkpoint_iteration is not None:
            selection = f"{selection}_iter_{run.choice.checkpoint_iteration:05d}"
        elif run.choice.best_iteration is not None:
            selection = f"{selection}_best_iter_{run.choice.best_iteration:05d}"
    # Keep the dataset in the output hierarchy to make dashboards/filtering easier.
    # Since run.run_name already contains names like resultsns3_80_proposed_safe,
    # this does not break uniqueness; it only groups results by dataset.
    base = Path(args.output_root).expanduser().resolve()
    if run.dataset_name:
        base = base / _safe_name(run.dataset_name)
    return (
        base
        / _safe_name(run.run_name)
        / f"{_safe_name(run.case)}_seed_{run.seed}_{selection}"
    )


def _write_sweep_index(output_root: Path, rows: Sequence[Dict[str, Any]]) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_csv(output_root / "sweep_evaluation_index.csv", index=False)
    with (output_root / "sweep_evaluation_index.json").open("w", encoding="utf-8") as f:
        json.dump(list(rows), f, indent=2, ensure_ascii=False, default=_json_safe)


def main() -> None:
    args = parser().parse_args()

    ray.init(address=args.ray_address or None, ignore_reinit_error=True, include_dashboard=False)
    summaries: List[Dict[str, Any]] = []
    try:
        if args.eval_sweeps:
            runs = discover_sweep_runs(args)
            if not runs:
                raise RuntimeError("No sweep runs with checkpoints were found")
            print(f"[info] Discovered {len(runs)} sweep runs")

            for idx, run in enumerate(runs, start=1):
                output_dir = _sweep_output_dir(args, run)
                print("\n" + "=" * 100)
                print(f"[{idx}/{len(runs)}] run={run.run_name} case={run.case} seed={run.seed}")
                if run.dataset_name:
                    print(f"dataset={run.dataset_name} dataset_id={run.dataset_id} dataset_dir={run.dataset_dir}")
                print(f"train_dir={run.train_dir}")
                print(f"checkpoint={run.choice.checkpoint}")
                print(f"selection={run.choice.selection} reason={run.choice.reason}")
                if run.choice.best_iteration is not None:
                    print(
                        f"best_metric={run.choice.metric} mode={run.choice.metric_mode} "
                        f"best_iter={run.choice.best_iteration} "
                        f"best_value={run.choice.best_metric_value} "
                        f"checkpoint_iter={run.choice.checkpoint_iteration}"
                    )
                print(f"output_dir={output_dir}")
                print("=" * 100)

                if args.skip_existing and (output_dir / "summary.json").exists():
                    print(f"[skip] Existing summary: {output_dir / 'summary.json'}")
                    summaries.append(
                        {
                            "status": "skipped_existing",
                            "run_name": run.run_name,
                            "case": run.case,
                            "seed": run.seed,
                            "train_dir": str(run.train_dir),
                            "checkpoint": str(run.choice.checkpoint),
                            "output_dir": str(output_dir),
                        }
                    )
                    continue

                try:
                    summary = evaluate_checkpoint(
                        args,
                        case=run.case,
                        checkpoint=run.choice.checkpoint,
                        output_dir=output_dir,
                        env_config_json=run.env_config_json,
                        seed=run.seed,
                        dataset_dir=run.dataset_dir,
                        extra_metadata={
                            "sweep_run_name": run.run_name,
                            "sweep_train_dir": str(run.train_dir),
                            "dataset_name": run.dataset_name,
                            "dataset_id": run.dataset_id,
                            "dataset_dir": str(run.dataset_dir) if run.dataset_dir else None,
                            "checkpoint_selection": run.choice.selection,
                            "checkpoint_selection_reason": run.choice.reason,
                            "checkpoint_metric": run.choice.metric,
                            "checkpoint_metric_mode": run.choice.metric_mode,
                            "checkpoint_best_iteration": run.choice.best_iteration,
                            "checkpoint_best_metric_value": run.choice.best_metric_value,
                            "checkpoint_iteration": run.choice.checkpoint_iteration,
                        },
                    )
                    summary["status"] = "ok"
                    summary["output_dir"] = str(output_dir)
                    summaries.append(summary)
                except Exception as error:
                    error_row = {
                        "status": "error",
                        "run_name": run.run_name,
                        "case": run.case,
                        "seed": run.seed,
                        "train_dir": str(run.train_dir),
                        "dataset_name": run.dataset_name,
                        "dataset_id": run.dataset_id,
                        "dataset_dir": str(run.dataset_dir) if run.dataset_dir else None,
                        "checkpoint": str(run.choice.checkpoint),
                        "output_dir": str(output_dir),
                        "error": str(error),
                        "traceback": traceback.format_exc(),
                    }
                    summaries.append(error_row)
                    print(f"[error] {error}")
                    print(error_row["traceback"])
                    if not args.continue_on_error:
                        raise

            _write_sweep_index(Path(args.output_root).expanduser().resolve(), summaries)
            print("\nSweep evaluation index written to:")
            print(Path(args.output_root).expanduser().resolve())
            return

        # Single-checkpoint mode.
        if args.case is None or args.checkpoint is None or args.output_dir is None:
            raise ValueError(
                "Single-checkpoint mode requires --case, --checkpoint and --output-dir. "
                "Use --eval-sweeps for sweep mode."
            )
        summary = evaluate_checkpoint(
            args,
            case=args.case,
            checkpoint=Path(args.checkpoint),
            output_dir=Path(args.output_dir),
            env_config_json=Path(args.env_config_json) if args.env_config_json else None,
            seed=args.seed,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False, default=_json_safe))
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
