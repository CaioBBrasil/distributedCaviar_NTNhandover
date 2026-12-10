#!/usr/bin/env python3
"""
Evaluate deterministic baseline policies on the current ILCHO environment.

This variant supports both single-dataset evaluation and multi-dataset
evaluation over folders such as Dataset/merged/resultsns3_20, ...,
Dataset/merged/resultsns3_100.

This version is compatible with the updated ilcho_env package, including:
  - type_env='paper', 'compact_cho' and 'full' through cases.py;
  - reward_mode='sigmoid_ilcho' and 'es_smooth' through cases.py;
  - discrete actions and optional continuous quantized actions;
  - reward_components, raw_action and quantized_action in the output tables.

Example
-------
python evaluate_baseline_policies_current.py \
  --case proposed \
  --measurement Dataset/new_dataset_merged/output_Satpathloss.json \
  --sat-positions Dataset/new_dataset_merged/output_sat_positions.json \
  --ue-positions Dataset/new_dataset_merged/output_ue_positions.json \
  --policies oracle_best_es holder max_es \
  --output-dir results/evaluation/baselines

Continuous-action case
----------------------
python evaluate_baseline_policies_current.py \
  --case continuous \
  --measurement Dataset/new_dataset_merged/output_Satpathloss.json \
  --policies oracle_best_es holder max_es
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from ilcho_env.cases import CASE_PROFILES, default_env_config, get_case_profile, make_core_env

from ilcho_env.ilcho_env import choEnvironment as ILCHOPettingZooEnv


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


@dataclass
class PolicyDecision:
    action: int
    selected_target: Optional[str]
    reason: str
    selected_current_esbps: Optional[float] = None
    selected_next_esbps: Optional[float] = None
    exact_hold: bool = False
    forced_nonhold: bool = False


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    dataset_id: str
    directory: Path
    measurement: Path
    sat_positions: Path
    ue_positions: Path

    @property
    def label(self) -> str:
        return f"{self.dataset_id} UEs" if self.dataset_id else self.name


def _candidate_group(env: ILCHOPettingZooEnv, agent: str, time_value: float) -> pd.DataFrame:
    """Return candidates that are actually inside the current action space."""
    del time_value  # The optimized environment already caches the current time.
    rows = env._candidate_rows_by_ue.get(str(agent), ())
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("candidate_rank").reset_index(drop=True)


def _link_at_time(
    env: ILCHOPettingZooEnv,
    time_value: float,
    agent: str,
    sat_name: str,
) -> Optional[Dict[str, Any]]:
    """Use one cached timestamp lookup for all Oracle-SE decisions at that step."""
    if getattr(env, "_baseline_lookup_time", None) != time_value:
        indices = env._timestamp_indices.get(time_value, ())
        rows = env.df.iloc[indices].to_dict("records")
        env._baseline_lookup_time = time_value
        env._baseline_lookup_rows = {
            (str(row["ue_name"]), str(row["gnb_name"])): row for row in rows
        }
    return env._baseline_lookup_rows.get((str(agent), str(sat_name)))


def _valid_group(
    env: ILCHOPettingZooEnv,
    agent: str,
    group: pd.DataFrame,
) -> pd.DataFrame:
    if group.empty:
        return group
    accessible = group["is_accessible"].astype(int).eq(1).to_numpy(copy=True)
    mask = np.asarray(env.actual_dict_masks.get(agent, []), dtype=np.int8).reshape(-1)
    if mask.size >= len(group):
        accessible &= mask[: len(group)].astype(bool)
    return group.loc[accessible].copy()


def _decision_from_row(
    row: pd.Series,
    action: int,
    reason: str,
    *,
    next_esbps: Optional[float] = None,
    exact_hold: bool = False,
    forced_nonhold: bool = False,
) -> PolicyDecision:
    return PolicyDecision(
        action=int(action),
        selected_target=str(row["gnb_name"]),
        reason=reason,
        selected_current_esbps=float(row.get("esbps", 0.0)),
        selected_next_esbps=next_esbps,
        exact_hold=bool(exact_hold),
        forced_nonhold=bool(forced_nonhold),
    )


def max_es_decision(env: ILCHOPettingZooEnv, agent: str) -> PolicyDecision:
    current_time = env.timestamps[env.current_t_idx]
    group = _candidate_group(env, agent, current_time)
    valid = _valid_group(env, agent, group)
    if valid.empty:
        return PolicyDecision(action=0, selected_target=None, reason="no_accessible_candidate")
    action = int(valid["esbps"].astype(float).idxmax())
    return _decision_from_row(group.iloc[action], action, "max_current_es")


def oracle_best_es_decision(
    env: ILCHOPettingZooEnv,
    agent: str,
    lookahead_steps: int = 1,
) -> PolicyDecision:
    """Choose the currently selectable candidate with best future ES."""
    current_idx = env.current_t_idx
    current_time = env.timestamps[current_idx]
    group = _candidate_group(env, agent, current_time)
    valid = _valid_group(env, agent, group)

    if valid.empty:
        return PolicyDecision(action=0, selected_target=None, reason="no_accessible_candidate")

    future_idx = current_idx + max(1, int(lookahead_steps))
    if future_idx >= env.episode_limit:
        action = int(valid["esbps"].astype(float).idxmax())
        return _decision_from_row(group.iloc[action], action, "oracle_final_step_fallback_current_es")

    future_time = env.timestamps[future_idx]
    best_action: Optional[int] = None
    best_next_es = -np.inf

    for action, row in valid.iterrows():
        sat_name = str(row["gnb_name"])
        future_row = _link_at_time(env, future_time, agent, sat_name)
        if future_row is None or int(future_row.get("is_accessible", 0)) != 1:
            continue
        future_es = float(future_row.get("esbps", 0.0))
        if not np.isfinite(future_es):
            continue
        if future_es > best_next_es:
            best_next_es = future_es
            best_action = int(action)

    if best_action is not None:
        return _decision_from_row(
            group.iloc[best_action],
            best_action,
            "oracle_best_future_es",
            next_esbps=float(best_next_es),
        )

    action = int(valid["esbps"].astype(float).idxmax())
    return _decision_from_row(group.iloc[action], action, "oracle_fallback_current_es")


def max_elevation_decision(env: ILCHOPettingZooEnv, agent: str) -> PolicyDecision:
    current_time = env.timestamps[env.current_t_idx]
    group = _candidate_group(env, agent, current_time)
    valid = _valid_group(env, agent, group)
    if valid.empty:
        return PolicyDecision(action=0, selected_target=None, reason="no_valid_candidate")
    action = int(valid["elevation_deg"].astype(float).idxmax())
    return _decision_from_row(group.iloc[action], action, "max_current_elevation")


def holder_decision(
    env: ILCHOPettingZooEnv,
    agent: str,
    rng: np.random.Generator,
) -> PolicyDecision:
    """Prefer keeping the current serving satellite when a safe action exists."""
    current_time = env.timestamps[env.current_t_idx]
    group = _candidate_group(env, agent, current_time)
    valid = _valid_group(env, agent, group)
    serving_sat = env.current_serving.get(agent)

    if valid.empty:
        return PolicyDecision(action=0, selected_target=None, reason="no_accessible_candidate")

    if serving_sat is not None:
        serving_matches = valid.index[valid["gnb_name"].astype(str).eq(str(serving_sat))].tolist()
        if serving_matches:
            action = int(serving_matches[0])
            return _decision_from_row(group.iloc[action], action, "hold_current_serving", exact_hold=True)

    serving_is_accessible = (
        serving_sat is not None
        and env._is_sat_accessible(agent, str(serving_sat))
    )

    if serving_is_accessible:
        serving_row = env._get_link_row(agent, str(serving_sat))
        d_serving = (
            None if serving_row is None else float(serving_row.get("distance_m", np.nan))
        )
        if d_serving is not None and not np.isfinite(d_serving):
            d_serving = None
        if d_serving is not None:
            execution_threshold = float(d_serving) - env.distance_offset_m

            prepared_sat = env.prepared_target.get(agent)
            if prepared_sat is not None:
                prepared_matches = valid.index[valid["gnb_name"].astype(str).eq(str(prepared_sat))].tolist()
                if prepared_matches:
                    prepared_action = int(prepared_matches[0])
                    prepared_distance = float(group.iloc[prepared_action]["distance_m"])
                    if prepared_distance >= execution_threshold:
                        return _decision_from_row(
                            group.iloc[prepared_action],
                            prepared_action,
                            "hold_safe_existing_prepared_target",
                        )

            safe = valid.loc[valid["distance_m"].astype(float) >= execution_threshold]
            if not safe.empty:
                action = int(safe["distance_m"].astype(float).idxmax())
                return _decision_from_row(group.iloc[action], action, "hold_safe_surrogate")

        action = int(valid["distance_m"].astype(float).idxmax())
        return _decision_from_row(
            group.iloc[action],
            action,
            "holder_forced_nonhold_no_noop_action",
            forced_nonhold=True,
        )

    action = int(rng.choice(valid.index.to_numpy(dtype=int)))
    return _decision_from_row(group.iloc[action], action, "holder_forced_random_recovery")


def choose_decision(
    policy: str,
    env: ILCHOPettingZooEnv,
    agent: str,
    oracle_lookahead: int,
    rng: np.random.Generator,
) -> PolicyDecision:
    if policy in {"oracle_best_es", "oracle_se"}:
        return oracle_best_es_decision(env, agent, lookahead_steps=oracle_lookahead)
    if policy == "holder":
        return holder_decision(env, agent, rng)
    if policy == "max_es":
        return max_es_decision(env, agent)
    if policy == "max_elevation":
        return max_elevation_decision(env, agent)
    raise ValueError(f"Unknown baseline policy: {policy}")


def _format_action_for_env(env: ILCHOPettingZooEnv, discrete_action: int) -> Any:
    """Allow discrete baseline policies to run in both action modes."""
    if getattr(env, "use_continuous_actions", False):
        return env.candidate_index_to_continuous_action(discrete_action)
    return int(discrete_action)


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



def _safe_name(value: Any) -> str:
    text = str(value or "").strip().replace(" ", "_")
    import re
    text = re.sub(r"[^A-Za-z0-9_.=-]+", "_", text)
    return text.strip("_") or "run"


def _normalise_dataset_name(value: str, prefix: str = "resultsns3_") -> str:
    value = str(value).strip().strip("/")
    if not value:
        raise ValueError("Empty dataset name/id")
    name = Path(value).name
    if name.startswith(prefix):
        return name
    return f"{prefix}{name}"


def _dataset_id_from_name(name: str, prefix: str = "resultsns3_") -> str:
    name = str(name)
    if name.startswith(prefix):
        return name[len(prefix):]
    return name


def _resolve_dataset_specs(args: argparse.Namespace) -> List[DatasetSpec]:
    root = Path(args.dataset_root).expanduser().resolve()
    requested = list(args.datasets or args.dataset_ids or [])
    if not requested:
        raise ValueError("No datasets were specified. Use --dataset-ids or --datasets.")

    specs: List[DatasetSpec] = []
    for item in requested:
        name = _normalise_dataset_name(str(item), prefix=args.dataset_prefix)
        directory = root / name
        measurement = directory / args.measurement_filename
        sat_positions = directory / args.sat_positions_filename
        ue_positions = directory / args.ue_positions_filename

        if not measurement.exists():
            raise FileNotFoundError(f"Measurement file not found for {name}: {measurement}")

        if args.use_position_logs and not args.allow_missing_position_logs:
            missing_positions = [str(path) for path in (sat_positions, ue_positions) if not path.exists()]
            if missing_positions:
                raise FileNotFoundError(
                    "Missing position file(s) for "
                    f"{name}: " + ", ".join(missing_positions)
                )

        specs.append(
            DatasetSpec(
                name=name,
                dataset_id=_dataset_id_from_name(name, prefix=args.dataset_prefix),
                directory=directory,
                measurement=measurement,
                sat_positions=sat_positions,
                ue_positions=ue_positions,
            )
        )
    return specs


def _dataset_metadata(dataset: Optional[DatasetSpec], case: str, policy: str) -> Dict[str, Any]:
    metadata: Dict[str, Any] = {
        "algorithm": policy,
        "baseline_policy": policy,
        "case": case,
    }
    if dataset is not None:
        metadata.update(
            {
                "dataset_name": dataset.name,
                "dataset_id": dataset.dataset_id,
                "dataset_label": dataset.label,
                "dataset_dir": str(dataset.directory),
                "measurement_path": str(dataset.measurement),
                "sat_position_path": str(dataset.sat_positions),
                "ue_position_path": str(dataset.ue_positions),
                "experiment": f"{dataset.name}_{case}_{policy}",
            }
        )
    return metadata


def _apply_dataset_to_args(args: argparse.Namespace, dataset: DatasetSpec, case: str) -> None:
    args.case = case
    args.measurement = dataset.measurement
    args.sat_positions = dataset.sat_positions
    args.ue_positions = dataset.ue_positions


def _serving_metrics_at_transition(env: ILCHOPettingZooEnv, time_value: float, agent: str) -> Dict[str, Any]:
    serving_sat = env.current_serving.get(agent)
    if serving_sat is None:
        return {
            "serving_sat": None,
            "serving_esbps": 0.0,
            "serving_rvt_s": 0.0,
            "serving_elevation_deg": 0.0,
            "serving_distance_m": None,
            "serving_load_ratio": 0.0,
        }

    row = _link_at_time(env, time_value, agent, str(serving_sat))
    load_ratio = env.sat_load[str(serving_sat)] / max(env.max_channels_per_sat, 1)
    if row is None:
        return {
            "serving_sat": str(serving_sat),
            "serving_esbps": 0.0,
            "serving_rvt_s": 0.0,
            "serving_elevation_deg": 0.0,
            "serving_distance_m": None,
            "serving_load_ratio": float(load_ratio),
        }

    return {
        "serving_sat": str(serving_sat),
        "serving_esbps": float(row.get("esbps", 0.0)),
        "serving_rvt_s": float(row.get("rvt_s", 0.0)),
        "serving_elevation_deg": float(row.get("elevation_deg", 0.0)),
        "serving_distance_m": float(row.get("distance_m", 0.0)),
        "serving_load_ratio": float(load_ratio),
    }


def _flatten_reward_components(prefix: str, components: Any) -> Dict[str, Any]:
    if not isinstance(components, dict):
        return {f"{prefix}{key}": np.nan for key in REWARD_COMPONENT_KEYS}
    return {f"{prefix}{key}": components.get(key, np.nan) for key in REWARD_COMPONENT_KEYS}


def run_episode(
    env: ILCHOPettingZooEnv,
    policy: str,
    output_dir: Path,
    seed: int,
    oracle_lookahead: int,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = dict(metadata or {})
    observations, infos = env.reset(seed=seed)
    del observations, infos

    transitions: List[Dict[str, Any]] = []
    step_rows: List[Dict[str, Any]] = []
    episode_return = 0.0
    rng = np.random.default_rng(seed)

    while env.agents:
        transition_idx = int(env.current_t_idx)
        transition_time = env.timestamps[transition_idx]
        active_agents = list(env.agents)
        serving_before = dict(env.current_serving)
        prepared_before = dict(env.prepared_target)

        decisions = {
            agent: choose_decision(policy, env, agent, oracle_lookahead, rng)
            for agent in active_agents
        }
        actions = {
            agent: _format_action_for_env(env, decision.action)
            for agent, decision in decisions.items()
        }

        _, rewards, _, _, infos = env.step(actions)

        step_reward = float(np.mean(list(rewards.values()))) if rewards else 0.0
        episode_return += step_reward

        step_event_counts = Counter()
        connected_count = 0
        esbps_all: List[float] = []
        esbps_connected: List[float] = []

        for agent in active_agents:
            info = infos.get(agent, {})
            decision = decisions[agent]
            serving_metrics = {
                "serving_sat": info.get("serving_sat"),
                "serving_esbps": float(info.get("serving_esbps", 0.0) or 0.0),
                "serving_rvt_s": float(info.get("serving_rvt_s", 0.0) or 0.0),
                "serving_elevation_deg": float(info.get("serving_elevation_deg", 0.0) or 0.0),
                "serving_distance_m": info.get("serving_distance_m"),
                "serving_load_ratio": float(info.get("serving_load_ratio", 0.0) or 0.0),
            }

            is_connected = serving_metrics["serving_sat"] is not None and not bool(info.get("outage", False))
            connected_count += int(is_connected)
            esbps = float(serving_metrics["serving_esbps"])
            esbps_all.append(esbps if is_connected else 0.0)
            if is_connected:
                esbps_connected.append(esbps)

            for key in EVENT_KEYS:
                step_event_counts[key] += int(bool(info.get(key, False)))

            row = {
                **metadata,
                "policy": policy,
                "case": getattr(env, "training_case", None),
                "type_env": getattr(env, "type_env", None),
                "reward_mode": getattr(env, "reward_mode", None),
                "use_continuous_actions": int(bool(getattr(env, "use_continuous_actions", False))),
                "time_idx": info.get("transition_time_idx", transition_idx + 1),
                "timestamp": info.get("transition_time", transition_time),
                "decision_time_idx": info.get("decision_time_idx", transition_idx),
                "decision_timestamp": info.get("decision_timestamp", transition_time),
                "transition_time_idx": info.get("transition_time_idx"),
                "transition_timestamp": info.get("transition_time"),
                "agent": agent,
                "action_discrete_policy": int(decision.action),
                "raw_action_env": info.get("raw_action"),
                "quantized_action_env": info.get("quantized_action", decision.action),
                "action_mode": info.get("action_mode"),
                "policy_reason": decision.reason,
                "policy_selected_target": decision.selected_target,
                "policy_selected_current_esbps": decision.selected_current_esbps,
                "policy_selected_next_esbps": decision.selected_next_esbps,
                "holder_exact_hold": int(decision.exact_hold),
                "holder_forced_nonhold": int(decision.forced_nonhold),
                "serving_before": serving_before.get(agent),
                "prepared_before": prepared_before.get(agent),
                "serving_after": env.current_serving.get(agent),
                "prepared_after": env.prepared_target.get(agent),
                "selected_target_env": info.get("selected_target", decision.selected_target),
                "execution_reason": info.get("execution_reason"),
                "execution_type": info.get("execution_type"),
                "execution_result": info.get("execution_result"),
                "execution_failure_reason": info.get("execution_failure_reason"),
                "d_target_m": info.get("d_target_m"),
                "d_serving_m": info.get("d_serving_m"),
                "reward_individual": info.get("individual_reward", rewards.get(agent, 0.0)),
                "reward_returned": rewards.get(agent, 0.0),
                "action_mask": json.dumps(_json_safe(info.get("action_mask")), separators=(",", ":")),
                "sat_load": json.dumps(_json_safe(info.get("sat_load", {})), separators=(",", ":")),
                **serving_metrics,
                **_flatten_reward_components("reward_component_", info.get("reward_components")),
            }
            for key in EVENT_KEYS:
                row[key] = int(bool(info.get(key, False)))
            transitions.append(row)

        n_agents = max(len(active_agents), 1)
        step_rows.append(
            {
                "policy": policy,
                "time_idx": transition_idx,
                "timestamp": transition_time,
                "reward": step_reward,
                "connected_ues": connected_count,
                "connected_fraction": connected_count / n_agents,
                "service_availability": connected_count / n_agents,
                "serving_esbps_mean_all": float(np.mean(esbps_all)) if esbps_all else 0.0,
                "serving_esbps_mean_connected": float(np.mean(esbps_connected)) if esbps_connected else 0.0,
                "max_sat_load": max(env.sat_load.values(), default=0),
                **{f"{key}_count": int(step_event_counts[key]) for key in EVENT_KEYS},
                "holder_exact_hold_count": sum(int(d.exact_hold) for d in decisions.values()),
                "holder_forced_nonhold_count": sum(int(d.forced_nonhold) for d in decisions.values()),
            }
        )

    transitions_df = pd.DataFrame(transitions)
    steps_df = pd.DataFrame(step_rows)
    if transitions_df.empty:
        raise RuntimeError("The episode did not generate transitions")

    per_ue_rows = []
    for agent, group in transitions_df.groupby("agent"):
        connected = group["serving_after"].notna() & group["outage"].astype(int).eq(0)
        connected_es = pd.to_numeric(group.loc[connected, "serving_esbps"], errors="coerce")
        all_es = pd.to_numeric(group["serving_esbps"], errors="coerce").fillna(0.0).where(connected, 0.0)
        ue_row = {
            "policy": policy,
            "agent": agent,
            "ue_steps": int(len(group)),
            "connected_steps": int(connected.sum()),
            "connected_fraction": float(connected.mean()),
            "service_availability": float(connected.mean()),
            "serving_esbps_mean_all": float(all_es.mean()),
            "serving_esbps_mean_connected": float(connected_es.mean()) if len(connected_es) else 0.0,
            "serving_esbps_median_connected": float(connected_es.median()) if len(connected_es) else 0.0,
        }
        for key in EVENT_KEYS:
            ue_row[f"{key}_count"] = int(pd.to_numeric(group[key], errors="coerce").fillna(0).sum())
        ue_row["holder_exact_hold_count"] = int(group["holder_exact_hold"].sum())
        ue_row["holder_forced_nonhold_count"] = int(group["holder_forced_nonhold"].sum())
        per_ue_rows.append(ue_row)

    per_ue_df = pd.DataFrame(per_ue_rows)
    connected = transitions_df["serving_after"].notna() & transitions_df["outage"].astype(int).eq(0)
    connected_es = pd.to_numeric(transitions_df.loc[connected, "serving_esbps"], errors="coerce")
    all_es = pd.to_numeric(transitions_df["serving_esbps"], errors="coerce").fillna(0.0).where(connected, 0.0)
    totals = {key: int(pd.to_numeric(transitions_df[key], errors="coerce").fillna(0).sum()) for key in EVENT_KEYS}

    summary = {
        **metadata,
        "policy": policy,
        "seed": int(seed),
        "steps": int(len(steps_df)),
        "n_agents": int(transitions_df["agent"].nunique()),
        "ue_steps": int(len(transitions_df)),
        "episode_return": float(episode_return),
        "avg_reward_per_step": float(episode_return / max(len(steps_df), 1)),
        "connected_fraction": float(connected.mean()),
        "service_availability": float(connected.mean()),
        "serving_esbps_mean_all_ue_steps": float(all_es.mean()),
        "serving_esbps_mean_connected": float(connected_es.mean()) if len(connected_es) else 0.0,
        "cho_success_rate": float(totals["cho_success"] / totals["cho_execution_attempt"]) if totals["cho_execution_attempt"] else None,
        **{f"{key}_count": value for key, value in totals.items()},
        "holder_exact_hold_count": int(transitions_df["holder_exact_hold"].sum()),
        "holder_forced_nonhold_count": int(transitions_df["holder_forced_nonhold"].sum()),
        "policy_reason_counts": {str(k): int(v) for k, v in transitions_df["policy_reason"].value_counts().items()},
    }

    transitions_df.to_csv(output_dir / "transitions.csv", index=False)
    steps_df.to_csv(output_dir / "steps.csv", index=False)
    per_ue_df.to_csv(output_dir / "per_ue.csv", index=False)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=_json_safe)
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump({**metadata, "policy": policy, "seed": int(seed)}, f, indent=2, ensure_ascii=False, default=_json_safe)
    return summary


def build_environment(args: argparse.Namespace) -> ILCHOPettingZooEnv:
    if args.measurement is None and args.dataframe is None:
        raise ValueError("--measurement or --dataframe is required in single-dataset mode.")
    profile = get_case_profile(args.case)
    env_config = default_env_config(args.case)
    env_config.update(
        {
            "case": args.case,
            "measurement_path": str(args.measurement),
            "dataframe_path": str(args.dataframe) if args.dataframe else None,
            "sat_position_path": str(args.sat_positions) if (args.sat_positions and args.use_position_logs) else None,
            "ue_position_path": str(args.ue_positions) if (args.ue_positions and args.use_position_logs) else None,
            "use_position_logs": bool(args.use_position_logs),
            "validate_invariants": bool(args.validate_invariants or args.strict),
            "copy_df": bool(args.copy_df),
            "cut_candidates_in_loader": bool(args.cut_candidates_in_loader),
            "n_candidates": args.n_candidates,
            "max_channels_per_sat": args.max_channels_per_sat,
            "load_ratio_invalid_threshold": args.load_balance_threshold,
            "using_lb_at_mask": True,
            "distance_offset_m": args.distance_offset_m,
            "min_elevation_deg": args.min_elevation_deg,
            "candidate_order": args.candidate_order,
            "time_col": args.time_col,
            "normalize": not args.no_normalize,
            "use_only_complete_ue_times": args.complete_times_only,
            "remove_times_with_invalid_values": not args.keep_invalid_times,
            "verbose_filter": args.verbose_filter,
            "debug_mode": False,
            "keep_debug_events": False,
            "debug_raise_on_invariant_error": bool(args.strict),
            "use_continuous_actions": profile.use_continuous_actions,
        }
    )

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

    return make_core_env(env_config)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    mode = parser.add_argument_group("mode")
    mode.add_argument("--multi-dataset", action="store_true", help="Evaluate the selected baselines for multiple datasets under --dataset-root.")
    mode.add_argument("--skip-existing", action="store_true", help="Skip a policy/case/dataset when summary.json already exists.")
    mode.add_argument("--continue-on-error", action="store_true", help="Continue multi-dataset evaluation when one run fails.")

    dataset = parser.add_argument_group("multi-dataset")
    dataset.add_argument("--dataset-root", type=Path, default=Path("Dataset/merged"), help="Root containing resultsns3_20, resultsns3_40, ...")
    dataset.add_argument("--dataset-ids", nargs="+", default=("20", "40", "60", "80", "100"), help="Dataset IDs. Values may be 20 or resultsns3_20.")
    dataset.add_argument("--datasets", nargs="+", default=None, help="Explicit dataset names/ids. Overrides --dataset-ids.")
    dataset.add_argument("--dataset-prefix", default="resultsns3_", help="Prefix used to build dataset folder names from numeric IDs.")
    dataset.add_argument("--measurement-filename", default="output_Satpathloss.json")
    dataset.add_argument("--sat-positions-filename", default="output_sat_positions.json")
    dataset.add_argument("--ue-positions-filename", default="output_ue_positions.json")
    dataset.add_argument("--allow-missing-position-logs", action="store_true", help="Allow missing position files when --use-position-logs is not used.")
    dataset.add_argument("--cases", nargs="+", choices=sorted(CASE_PROFILES), default=("paper", "proposed", "continuous"), help="Cases to evaluate in multi-dataset mode.")

    parser.add_argument("--case", choices=sorted(CASE_PROFILES), default="proposed")
    parser.add_argument("--measurement", type=Path, default=None)
    parser.add_argument("--dataframe", type=Path, default=None)
    parser.add_argument("--sat-positions", type=Path, default=None)
    parser.add_argument("--ue-positions", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("results/evaluation/baselines"))
    parser.add_argument(
        "--policies",
        nargs="+",
        choices=("oracle_se", "oracle_best_es", "holder", "max_elevation", "max_es"),
        default=("holder", "oracle_se", "max_elevation"),
    )
    parser.add_argument("--oracle-lookahead", type=int, default=1)
    parser.add_argument("--n-candidates", type=int, default=17)
    parser.add_argument("--max-channels-per-sat", type=int, default=8)
    parser.add_argument("--load-balance-threshold", type=float, default=0.70)
    parser.add_argument("--distance-offset-m", type=float, default=50_000.0)
    parser.add_argument("--min-elevation-deg", type=float, default=30.0)
    parser.add_argument("--candidate-order", choices=("distance", "max_es", "max_rvt", "paper_like", "gnb_name"), default="distance")
    parser.add_argument("--time-col", default="timestamp")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--complete-times-only", action="store_true")
    parser.add_argument("--keep-invalid-times", action="store_true")
    parser.add_argument("--verbose-filter", action="store_true")
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--strict", action="store_true", help="Raise if the environment detects an invariant violation.")

    # Optimized environment controls. Defaults mirror the optimized training script:
    # no position-log merge, no invariant validation, and no DataFrame copy.
    parser.add_argument("--use-position-logs", action="store_true", help="Merge satellite/UE position logs into the dataset. Disabled by default for speed.")
    parser.add_argument("--validate-invariants", action="store_true", help="Run expensive environment invariant checks during evaluation.")
    parser.add_argument("--copy-df", action="store_true", help="Force the environment to copy the cached DataFrame.")
    parser.add_argument("--cut-candidates-in-loader", action="store_true", help="Physically keep only top-N candidates in the loaded DataFrame. Faster, but changes serving/prepared lookup semantics.")

    # ES-smooth reward override parameters. They are only used by cases whose
    # CaseProfile has reward_mode='es_smooth'.
    parser.add_argument("--es-reward-weight", type=float, default=None)
    parser.add_argument("--prep-reward-weight", type=float, default=None)
    parser.add_argument("--ho-gain-weight", type=float, default=None)
    parser.add_argument("--ho-cost", type=float, default=None)
    parser.add_argument("--hof-cost", type=float, default=None)
    parser.add_argument("--outage-cost", type=float, default=None)
    parser.add_argument("--invalid-action-cost", type=float, default=None)
    parser.add_argument("--prep-sigmoid-scale", type=float, default=None)
    return parser.parse_args()


def _evaluate_one_policy(args: argparse.Namespace, *, dataset: Optional[DatasetSpec], case: str, policy: str, output_dir: Path) -> Dict[str, Any]:
    profile = get_case_profile(case)
    metadata = _dataset_metadata(dataset, case, policy)

    print("\n" + "=" * 80)
    if dataset is not None:
        print(f"Dataset={dataset.name} ({dataset.label})")
    print(f"Evaluating policy={policy} case={case} type_env={profile.type_env} reward={profile.reward_mode}")
    print(f"output={output_dir}")
    print("=" * 80)

    if args.skip_existing and (output_dir / "summary.json").exists():
        print(f"[skip] Existing summary: {output_dir / 'summary.json'}")
        summary = {**metadata, "policy": policy, "case": case, "status": "skipped_existing", "output_dir": str(output_dir)}
        return summary

    env = build_environment(args)
    try:
        summary = run_episode(env, policy, output_dir, args.seed, args.oracle_lookahead, metadata=metadata)
        summary["status"] = "ok"
        summary["output_dir"] = str(output_dir)
        print(json.dumps(summary, indent=2, ensure_ascii=False, default=_json_safe))
        return summary
    finally:
        env.close()


def _write_index(output_dir: Path, summaries: List[Dict[str, Any]], filename_prefix: str = "baseline_evaluation") -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    combined = pd.DataFrame(summaries)
    combined.to_csv(output_dir / f"{filename_prefix}_summary.csv", index=False)
    with (output_dir / f"{filename_prefix}_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False, default=_json_safe)


def main() -> None:
    args = parse_args()
    if args.oracle_lookahead < 1:
        raise ValueError("--oracle-lookahead must be at least 1")

    root_output = args.output_dir.expanduser().resolve()
    root_output.mkdir(parents=True, exist_ok=True)
    summaries: List[Dict[str, Any]] = []

    if args.multi_dataset:
        datasets = _resolve_dataset_specs(args)
        cases = list(args.cases or ("paper", "proposed", "continuous"))

        print(f"[info] Multi-dataset baseline evaluation")
        print(f"[info] datasets={[d.name for d in datasets]}")
        print(f"[info] cases={cases}")
        print(f"[info] policies={list(args.policies)}")
        print(f"[info] output={root_output}")

        for dataset_spec in datasets:
            for case in cases:
                _apply_dataset_to_args(args, dataset_spec, case)
                for policy in args.policies:
                    policy_output = (
                        root_output
                        / _safe_name(dataset_spec.name)
                        / f"{_safe_name(dataset_spec.name)}_{_safe_name(case)}"
                        / _safe_name(policy)
                    )
                    try:
                        summaries.append(
                            _evaluate_one_policy(
                                args,
                                dataset=dataset_spec,
                                case=case,
                                policy=policy,
                                output_dir=policy_output,
                            )
                        )
                    except Exception as error:
                        error_row = {
                            "status": "error",
                            "dataset_name": dataset_spec.name,
                            "dataset_id": dataset_spec.dataset_id,
                            "case": case,
                            "policy": policy,
                            "output_dir": str(policy_output),
                            "error": str(error),
                        }
                        summaries.append(error_row)
                        print(f"[error] dataset={dataset_spec.name} case={case} policy={policy}: {error}")
                        if not args.continue_on_error:
                            raise

        _write_index(root_output, summaries, filename_prefix="baseline_multi_dataset")
        print("\nResults saved to:")
        print(root_output)
        print("\nSummary:")
        print(pd.DataFrame(summaries).to_string(index=False))
        return

    # Single-dataset compatibility mode.
    if args.measurement is None and args.dataframe is None:
        raise ValueError("Single-dataset mode requires --measurement or --dataframe.")

    profile = get_case_profile(args.case)
    case_output = root_output / args.case
    case_output.mkdir(parents=True, exist_ok=True)

    for policy in args.policies:
        policy_output = case_output / policy
        try:
            summaries.append(
                _evaluate_one_policy(
                    args,
                    dataset=None,
                    case=args.case,
                    policy=policy,
                    output_dir=policy_output,
                )
            )
        except Exception as error:
            error_row = {"status": "error", "case": args.case, "policy": policy, "output_dir": str(policy_output), "error": str(error)}
            summaries.append(error_row)
            print(f"[error] case={args.case} policy={policy}: {error}")
            if not args.continue_on_error:
                raise

    combined = pd.DataFrame(summaries)
    combined.to_csv(case_output / "combined_summary.csv", index=False)
    _write_index(root_output, summaries, filename_prefix="baseline_single_dataset")
    print("\nResults saved to:")
    print(case_output)
    print("\nSummary:")
    print(combined.to_string(index=False))


if __name__ == "__main__":
    main()
