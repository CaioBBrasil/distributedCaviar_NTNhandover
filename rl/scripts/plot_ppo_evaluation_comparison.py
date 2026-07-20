#!/usr/bin/env python3
"""
Build a clean ILCHO evaluation dashboard from results/evaluation.

This version also understands the sweep-evaluation layouts produced by
`evaluate_ppo_sweeps.py` and `evaluate_ppo_multiagent_multi_dataset.py`, e.g.:

  results/evaluation/rllib_ppo_sweeps/<sweep_run>/<case_seed_selection>/...
  results/evaluation/rllib_ppo_sweeps_multi_dataset/<dataset>/<sweep_run>/<case_seed_selection>/...

In those layouts, run labels are derived from `sweep_run_name`, dataset metadata,
and checkpoint metadata rather than collapsing all PPO runs into a single
`PPO - Proposed` label.

The script is intentionally conservative: physical KPIs are recomputed from
transitions.csv and do not trust precomputed steps.csv/summary.json values.
This avoids contradictions between time-series plots and UE-step distributions.

Outputs:
  - comparison_summary.csv
  - normalized_transitions.csv
  - normalized_steps.csv
  - dashboard.html
  - figures_html/*.html
  - figures_pdf/*.pdf
  - figures_pdf/all_figures.pdf

Example:
  python plot_ilcho_evaluation_dashboard.py \
      --evaluation-root results/evaluation \
      --output-dir results/evaluation/clean_dashboard \
      --rolling-window 20

It also accepts a zip file:
  python plot_ilcho_evaluation_dashboard.py \
      --evaluation-root evaluation.zip \
      --output-dir results/evaluation/clean_dashboard
"""
from __future__ import annotations

import argparse
import html
import json
import math
import re
import shutil
import tempfile
import warnings
import webbrowser
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


EVENT_COLUMNS = [
    "preparation_changed",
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
]

EVENT_DISPLAY = {
    "preparation_changed": "Preparation changed",
    "prepared_target_expired": "Prepared target expired",
    "desired_handover": "Desired HO",
    "cho_execution_attempt": "CHO attempt",
    "cho_success": "CHO success",
    "cho_failure": "CHO failure",
    "attach_attempt": "Attach attempt",
    "attach_success": "Attach success",
    "attach_failure": "Attach failure",
    "forced_reconnect_attempt": "Forced reconnect attempt",
    "forced_reconnect_success": "Forced reconnect success",
    "forced_reconnect_failure": "Forced reconnect failure",
    "hof": "HOF",
    "outage": "Outage",
    "invalid_action": "Invalid action",
    "no_candidate": "No candidate",
}

REWARD_COMPONENT_PREFIX = "reward_component_"

POLICY_DISPLAY = {
    "oracle_best_es": "Oracle Best-ES",
    "holder": "Holder",
    "max_es": "Max-ES",
    "ppo_rllib": "PPO",
    "ppo": "PPO",
}

CASE_DISPLAY = {
    "paper": "Paper",
    "proposed": "Proposed",
    "proposed_full": "Proposed full",
    "continuous": "Continuous action",
}


@dataclass(frozen=True)
class RunSpec:
    label: str
    algorithm: str
    case: str
    directory: Path
    experiment: str = ""
    dataset_name: str = ""
    dataset_label: str = ""
    dataset_id: Optional[int] = None
    checkpoint_selection: str = ""
    checkpoint_iteration: Optional[int] = None
    checkpoint_best_iteration: Optional[int] = None
    checkpoint_best_metric_value: Optional[float] = None
    checkpoint_metric: str = ""


@dataclass
class RunData:
    spec: RunSpec
    summary_json: Dict[str, Any]
    transitions: pd.DataFrame


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        warnings.warn(f"Could not read {path}: {exc}")
        return {}


def _as_bool_series(values: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(values):
        return values.fillna(False).astype(bool)
    if pd.api.types.is_numeric_dtype(values):
        return pd.to_numeric(values, errors="coerce").fillna(0).astype(float).ne(0)
    return values.astype(str).str.strip().str.lower().isin({"1", "true", "yes", "y", "sim"})


def _numeric(dataframe: pd.DataFrame, column: str, default: float = 0.0) -> pd.Series:
    if column not in dataframe.columns:
        return pd.Series(default, index=dataframe.index, dtype=float)
    return pd.to_numeric(dataframe[column], errors="coerce").fillna(default).astype(float)


def _string_valid_connection(values: pd.Series) -> pd.Series:
    text = values.astype(str).str.strip().str.lower()
    return values.notna() & text.ne("") & text.ne("none") & text.ne("nan") & text.ne("null")


def _case_label(case: str) -> str:
    return CASE_DISPLAY.get(str(case), str(case).replace("_", " ").title())


def _algorithm_label(name: str) -> str:
    return POLICY_DISPLAY.get(str(name), str(name).replace("_", " ").title())


def _clean_label_part(value: Any) -> str:
    text = str(value or "").strip()
    text = text.replace("results/evaluation/", "")
    text = text.replace("results/rllib_ppo_sweeps/", "")
    text = text.replace("results/rllib_ppo_sweeps_multi_dataset/", "")
    return text


_DATASET_RE = re.compile(r"resultsns3[_-]?(\d+)", re.IGNORECASE)


def _dataset_id_from_text(value: Any) -> Optional[int]:
    match = _DATASET_RE.search(str(value or ""))
    if not match:
        return None
    try:
        return int(match.group(1))
    except (TypeError, ValueError):
        return None


def _normalise_dataset_name(value: Any) -> str:
    text = str(value or "").strip().strip("/")
    if not text:
        return ""
    name = Path(text).name
    dataset_id = _dataset_id_from_text(name)
    if dataset_id is not None:
        return f"resultsns3_{dataset_id}"
    return name


def _looks_like_dataset_name(value: Any) -> bool:
    return _dataset_id_from_text(value) is not None


def _infer_dataset(directory: Path, metadata: Dict[str, Any], root: Optional[Path] = None, experiment: str = "") -> Tuple[str, str, Optional[int]]:
    """Infer dataset identity from metadata or from the multi-dataset path layout.

    The new evaluator writes outputs as:
        <root>/<dataset_name>/<sweep_run_name>/<case_seed_selection>/
    and also stores dataset_name/dataset_id in metadata.json/summary.json. This
    helper keeps the plotter compatible with both that layout and older outputs.
    """
    for key in ("dataset_name", "dataset", "dataset_label"):
        value = metadata.get(key)
        if value:
            name = _normalise_dataset_name(value)
            dataset_id = _dataset_id_from_text(name)
            label = f"{dataset_id} UEs" if dataset_id is not None else name
            return name, label, dataset_id

    explicit_id = metadata.get("dataset_id")
    if explicit_id is not None:
        try:
            dataset_id = int(explicit_id)
            return f"resultsns3_{dataset_id}", f"{dataset_id} UEs", dataset_id
        except (TypeError, ValueError):
            pass

    if root is not None:
        try:
            rel = directory.relative_to(root)
            if rel.parts and _looks_like_dataset_name(rel.parts[0]):
                name = _normalise_dataset_name(rel.parts[0])
                dataset_id = _dataset_id_from_text(name)
                label = f"{dataset_id} UEs" if dataset_id is not None else name
                return name, label, dataset_id
        except ValueError:
            pass

    # Fallback: search the whole path and the experiment name.
    for value in (experiment, *directory.parts):
        dataset_id = _dataset_id_from_text(value)
        if dataset_id is not None:
            return f"resultsns3_{dataset_id}", f"{dataset_id} UEs", dataset_id

    return "", "", None


def _summary_or_metadata(directory: Path, summary: Dict[str, Any]) -> Dict[str, Any]:
    """Merge summary.json and metadata.json, preserving all sweep metadata.

    `evaluate_ppo_sweeps.py` writes the sweep name and checkpoint-selection
    information into both metadata/summary. Reading both makes this plotter
    tolerant to partial outputs and older evaluator versions.
    """
    metadata = _read_json(directory / "metadata.json")
    merged: Dict[str, Any] = {}
    merged.update(metadata)
    merged.update(summary)
    return merged


def _infer_experiment(directory: Path, metadata: Dict[str, Any], root: Optional[Path] = None) -> str:
    for key in ("sweep_run_name", "run_name", "experiment", "experiment_name"):
        value = metadata.get(key)
        if value:
            return _clean_label_part(value)

    # Sweep-evaluation outputs are usually:
    #   <root>/<run_name>/<case_seed_selection>/transitions.csv
    # Multi-dataset sweep evaluations are:
    #   <root>/<dataset_name>/<run_name>/<case_seed_selection>/transitions.csv
    # In the multi-dataset layout, rel.parts[0] is the dataset and
    # rel.parts[1] is the actual sweep run name.
    if root is not None:
        try:
            rel = directory.relative_to(root)
            if len(rel.parts) >= 3 and _looks_like_dataset_name(rel.parts[0]):
                return rel.parts[1]
            if len(rel.parts) >= 2:
                return rel.parts[0]
        except ValueError:
            pass

    # Baselines usually live under baselines/<case>/<policy>. Keep their
    # algorithm label as the experiment name.
    if directory.parent.name in CASE_DISPLAY or directory.parent.name in {"paper", "proposed", "proposed_full", "continuous"}:
        return directory.name

    return directory.name


def _int_or_none(value: Any) -> Optional[int]:
    try:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _float_or_none(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        value = float(value)
        return value if np.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def _checkpoint_tag(metadata: Dict[str, Any]) -> str:
    selection = str(metadata.get("checkpoint_selection") or "").strip()
    checkpoint_it = _int_or_none(metadata.get("checkpoint_iteration"))
    best_it = _int_or_none(metadata.get("checkpoint_best_iteration"))

    if selection in {"best", "best_or_final"}:
        if best_it is not None and checkpoint_it is not None:
            return f"best@{best_it}/ckpt@{checkpoint_it}"
        if best_it is not None:
            return f"best@{best_it}"
        if checkpoint_it is not None:
            return f"best-ckpt@{checkpoint_it}"
        return "best"

    if selection in {"latest", "last"}:
        return f"latest@{checkpoint_it}" if checkpoint_it is not None else "latest"

    if selection == "final":
        return "final"

    # Single-checkpoint mode has no checkpoint_selection. Use checkpoint dir name.
    checkpoint = metadata.get("checkpoint")
    if checkpoint:
        name = Path(str(checkpoint)).name
        return name.replace("iteration_", "iter_")
    return ""


def _infer_label(
    directory: Path,
    algorithm: str,
    case: str,
    metadata: Optional[Dict[str, Any]] = None,
    root: Optional[Path] = None,
    label_mode: str = "auto",
) -> str:
    metadata = metadata or {}
    experiment = _infer_experiment(directory, metadata, root=root)
    ckpt_tag = _checkpoint_tag(metadata)
    case_label = _case_label(case)

    if label_mode == "legacy":
        return f"{algorithm} - {case_label}"

    if label_mode == "compact":
        base = experiment or f"{algorithm}_{case}"
        return f"{base} [{ckpt_tag}]" if ckpt_tag else base

    if label_mode == "full":
        base = f"{experiment} — {algorithm} — {case_label}"
        return f"{base} — {ckpt_tag}" if ckpt_tag else base

    # auto: sweep runs use the experiment name; normal baseline/eval dirs use
    # a readable algorithm-case label.
    is_sweep = bool(metadata.get("sweep_run_name") or metadata.get("sweep_train_dir"))
    if is_sweep:
        base = experiment or f"{algorithm}_{case}"
        return f"{base} [{ckpt_tag}]" if ckpt_tag else base

    # For non-sweep PPO outputs under names like ppo_proposed_seed0, preserve
    # the directory name to avoid merging multiple seeds.
    if algorithm == "PPO" and directory.name.lower().startswith("ppo"):
        return directory.name

    return f"{algorithm} - {case_label}"


def _infer_case(directory: Path, summary: Dict[str, Any], transitions_head: pd.DataFrame) -> str:
    for source in (summary,):
        case = source.get("case")
        if case:
            return str(case).lower()
    if "case" in transitions_head.columns and not transitions_head.empty:
        values = transitions_head["case"].dropna().astype(str)
        if not values.empty:
            return values.iloc[0].lower()
    parts = [p.lower() for p in directory.parts]
    for name in ("paper", "proposed_full", "proposed", "continuous"):
        if name in parts or any(name in p for p in parts):
            return name
    return "unknown"


def _infer_algorithm(directory: Path, summary: Dict[str, Any], transitions_head: pd.DataFrame) -> str:
    if "policy" in transitions_head.columns and not transitions_head.empty:
        values = transitions_head["policy"].dropna().astype(str)
        if not values.empty:
            return _algorithm_label(values.iloc[0])
    if summary.get("policy"):
        return _algorithm_label(str(summary["policy"]))
    if summary.get("algorithm"):
        return _algorithm_label(str(summary["algorithm"]))
    if directory.name.startswith("ppo") or "ppo" in directory.name.lower():
        return "PPO"
    return directory.name.replace("_", " ").title()


def _prepare_evaluation_root(evaluation_root: Path, output_dir: Path) -> Path:
    evaluation_root = evaluation_root.expanduser().resolve()
    if evaluation_root.is_file() and evaluation_root.suffix.lower() == ".zip":
        extracted_root = output_dir.expanduser().resolve() / "_extracted_input"
        if extracted_root.exists():
            shutil.rmtree(extracted_root)
        extracted_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(evaluation_root, "r") as zf:
            zf.extractall(extracted_root)
        candidates = [extracted_root / "evaluation", extracted_root]
        for candidate in candidates:
            if candidate.exists() and any(candidate.rglob("transitions.csv")):
                return candidate.resolve()
        return extracted_root.resolve()

    if not evaluation_root.exists():
        raise FileNotFoundError(f"Evaluation root does not exist: {evaluation_root}")

    nested = evaluation_root / "evaluation"
    if nested.exists() and any(nested.rglob("transitions.csv")):
        return nested.resolve()
    return evaluation_root.resolve()


def discover_run_dirs(root: Path) -> List[Path]:
    dirs = sorted({path.parent for path in root.rglob("transitions.csv")})
    return dirs


def normalize_transition_dataframe(df: pd.DataFrame, spec: RunSpec) -> pd.DataFrame:
    if df.empty:
        return df

    out = df.copy()
    out["run_label"] = spec.label
    out["algorithm"] = spec.algorithm
    out["case"] = spec.case
    out["case_label"] = _case_label(spec.case)
    out["experiment"] = spec.experiment
    out["dataset_name"] = spec.dataset_name
    out["dataset_label"] = spec.dataset_label
    out["dataset_id"] = spec.dataset_id if spec.dataset_id is not None else np.nan
    out["checkpoint_selection"] = spec.checkpoint_selection
    out["checkpoint_iteration"] = spec.checkpoint_iteration
    out["checkpoint_best_iteration"] = spec.checkpoint_best_iteration
    out["checkpoint_best_metric_value"] = spec.checkpoint_best_metric_value
    out["checkpoint_metric"] = spec.checkpoint_metric
    out["directory"] = str(spec.directory)

    if "time_idx" not in out.columns:
        if "step" in out.columns:
            out["time_idx"] = out["step"]
        else:
            raise ValueError(f"{spec.label}: transitions.csv has no time_idx/step column")
    out["time_idx"] = pd.to_numeric(out["time_idx"], errors="coerce").astype("Int64")

    if "agent" not in out.columns:
        for fallback in ("ue_name", "ue", "agent_id"):
            if fallback in out.columns:
                out["agent"] = out[fallback].astype(str)
                break
    if "agent" not in out.columns:
        out["agent"] = "agent_0"
    out["agent"] = out["agent"].astype(str)

    if "outage" in out.columns:
        outage = _as_bool_series(out["outage"])
    else:
        outage = pd.Series(False, index=out.index)
    out["outage_bool"] = outage

    serving_col = None
    for candidate in ("serving_sat", "serving_after", "serving"):
        if candidate in out.columns:
            serving_col = candidate
            break
    if serving_col is not None:
        has_serving = _string_valid_connection(out[serving_col])
    else:
        has_serving = pd.Series(False, index=out.index)
    out["has_serving"] = has_serving
    out["connected"] = has_serving & (~outage)

    if "serving_esbps" not in out.columns:
        for candidate in ("esbps", "serving_es"):
            if candidate in out.columns:
                out["serving_esbps"] = out[candidate]
                break
    out["serving_esbps_raw"] = _numeric(out, "serving_esbps", default=0.0)
    out["effective_esbps"] = out["serving_esbps_raw"].where(out["connected"], 0.0)
    out["connected_esbps"] = out["serving_esbps_raw"].where(out["connected"], np.nan)

    reward_source = None
    for candidate in ("reward_returned", "reward", "global_reward", "individual_reward"):
        if candidate in out.columns:
            reward_source = candidate
            break
    out["reward_used"] = _numeric(out, reward_source, default=0.0) if reward_source else 0.0

    for event in EVENT_COLUMNS:
        if event in out.columns:
            out[event] = _as_bool_series(out[event]).astype(int)
        else:
            out[event] = 0

    for column in ("raw_action_env", "quantized_action_env", "action", "action_discrete_policy"):
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce")

    # Preserve reward components numerically when they exist.
    for column in out.columns:
        if column.startswith(REWARD_COMPONENT_PREFIX):
            out[column] = pd.to_numeric(out[column], errors="coerce")

    return out.dropna(subset=["time_idx"]).reset_index(drop=True)


def load_runs(
    root: Path,
    label_mode: str = "auto",
    run_filter: Optional[str] = None,
    cases: Optional[Sequence[str]] = None,
    dataset_filter: Optional[str] = None,
    datasets: Optional[Sequence[str]] = None,
) -> List[RunData]:
    runs: List[RunData] = []
    used_labels: Dict[str, int] = {}
    compiled_filter = None
    if run_filter:
        compiled_filter = re.compile(run_filter)
    compiled_dataset_filter = re.compile(dataset_filter) if dataset_filter else None
    allowed_cases = set(cases or [])
    allowed_datasets = {_normalise_dataset_name(v) for v in (datasets or [])}

    for directory in discover_run_dirs(root):
        transitions_path = directory / "transitions.csv"
        summary = _read_json(directory / "summary.json")
        metadata = _summary_or_metadata(directory, summary)
        try:
            head = pd.read_csv(transitions_path, nrows=20)
        except Exception as exc:
            warnings.warn(f"Skipping {directory}: could not read transitions head: {exc}")
            continue

        case = _infer_case(directory, metadata, head)
        if allowed_cases and case not in allowed_cases:
            continue

        algorithm = _infer_algorithm(directory, metadata, head)
        experiment = _infer_experiment(directory, metadata, root=root)
        dataset_name, dataset_label, dataset_id = _infer_dataset(directory, metadata, root=root, experiment=experiment)

        if allowed_datasets and dataset_name not in allowed_datasets and str(dataset_id or "") not in allowed_datasets:
            continue
        dataset_searchable = " ".join([dataset_name, dataset_label, str(dataset_id or ""), str(directory), experiment])
        if compiled_dataset_filter and not compiled_dataset_filter.search(dataset_searchable):
            continue

        label = _infer_label(directory, algorithm, case, metadata=metadata, root=root, label_mode=label_mode)

        searchable = " ".join([str(directory), label, experiment, dataset_name, dataset_label, str(dataset_id or ""), case, algorithm])
        if compiled_filter and not compiled_filter.search(searchable):
            continue

        # Avoid accidental collisions when several sweep runs share the same
        # pretty label. This is critical because groupby(run_label) drives all
        # plots.
        count = used_labels.get(label, 0)
        used_labels[label] = count + 1
        if count:
            label = f"{label} #{count + 1}"

        spec = RunSpec(
            label=label,
            algorithm=algorithm,
            case=case,
            directory=directory.resolve(),
            experiment=experiment,
            dataset_name=dataset_name,
            dataset_label=dataset_label,
            dataset_id=dataset_id,
            checkpoint_selection=str(metadata.get("checkpoint_selection") or ""),
            checkpoint_iteration=_int_or_none(metadata.get("checkpoint_iteration")),
            checkpoint_best_iteration=_int_or_none(metadata.get("checkpoint_best_iteration")),
            checkpoint_best_metric_value=_float_or_none(metadata.get("checkpoint_best_metric_value")),
            checkpoint_metric=str(metadata.get("checkpoint_metric") or ""),
        )

        try:
            raw = pd.read_csv(transitions_path)
            transitions = normalize_transition_dataframe(raw, spec)
        except Exception as exc:
            warnings.warn(f"Skipping {directory}: could not normalize transitions: {exc}")
            continue

        if transitions.empty:
            warnings.warn(f"Skipping {directory}: empty transitions.csv")
            continue
        runs.append(RunData(spec=spec, summary_json=metadata, transitions=transitions))

    if not runs:
        raise RuntimeError(f"No valid runs found under {root}")
    return runs


def build_steps(transitions: pd.DataFrame) -> pd.DataFrame:
    reward_components = [c for c in transitions.columns if c.startswith(REWARD_COMPONENT_PREFIX)]

    agg: Dict[str, Tuple[str, str]] = {
        "connected_fraction": ("connected", "mean"),
        "service_availability": ("connected", "mean"),
        "effective_esbps_mean": ("effective_esbps", "mean"),
        "connected_esbps_mean": ("connected_esbps", "mean"),
        "reward_mean": ("reward_used", "mean"),
        "connected_ues": ("connected", "sum"),
        "ue_count": ("agent", "count"),
    }
    for event in EVENT_COLUMNS:
        agg[f"{event}_count"] = (event, "sum")
    for component in reward_components:
        agg[component] = (component, "mean")

    steps = (
        transitions.groupby(["run_label", "dataset_name", "dataset_label", "algorithm", "case", "case_label", "time_idx"], as_index=False)
        .agg(**agg)
        .sort_values(["run_label", "time_idx"])
        .reset_index(drop=True)
    )
    return steps


def build_per_ue(transitions: pd.DataFrame) -> pd.DataFrame:
    agg: Dict[str, Tuple[str, str]] = {
        "ue_steps": ("time_idx", "count"),
        "service_availability": ("connected", "mean"),
        "effective_esbps_mean": ("effective_esbps", "mean"),
        "connected_esbps_mean": ("connected_esbps", "mean"),
        "effective_esbps_median": ("effective_esbps", "median"),
    }
    for event in EVENT_COLUMNS:
        agg[f"{event}_count"] = (event, "sum")

    per_ue = (
        transitions.groupby(["run_label", "dataset_name", "dataset_label", "algorithm", "case", "case_label", "agent"], as_index=False)
        .agg(**agg)
        .sort_values(["run_label", "agent"])
        .reset_index(drop=True)
    )
    return per_ue


def build_summary(transitions: pd.DataFrame, steps: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, group in transitions.groupby(["run_label", "algorithm", "case", "case_label"]):
        run_label, algorithm, case, case_label = keys
        step_group = steps[steps["run_label"].eq(run_label)]
        n_steps = int(group["time_idx"].nunique())
        ue_steps = int(len(group))
        cho_attempts = float(group["cho_execution_attempt"].sum())
        cho_success = float(group["cho_success"].sum())
        hof_count = float(group["hof"].sum())
        cho_failure = float(group["cho_failure"].sum())
        row: Dict[str, Any] = {
            "run_label": run_label,
            "experiment": str(group["experiment"].iloc[0]) if "experiment" in group.columns else "",
            "dataset_name": str(group["dataset_name"].iloc[0]) if "dataset_name" in group.columns else "",
            "dataset_label": str(group["dataset_label"].iloc[0]) if "dataset_label" in group.columns else "",
            "dataset_id": group["dataset_id"].iloc[0] if "dataset_id" in group.columns else np.nan,
            "algorithm": algorithm,
            "case": case,
            "case_label": case_label,
            "checkpoint_selection": str(group["checkpoint_selection"].iloc[0]) if "checkpoint_selection" in group.columns else "",
            "checkpoint_iteration": group["checkpoint_iteration"].iloc[0] if "checkpoint_iteration" in group.columns else np.nan,
            "checkpoint_best_iteration": group["checkpoint_best_iteration"].iloc[0] if "checkpoint_best_iteration" in group.columns else np.nan,
            "checkpoint_best_metric_value": group["checkpoint_best_metric_value"].iloc[0] if "checkpoint_best_metric_value" in group.columns else np.nan,
            "checkpoint_metric": str(group["checkpoint_metric"].iloc[0]) if "checkpoint_metric" in group.columns else "",
            "n_steps": n_steps,
            "n_agents": int(group["agent"].nunique()),
            "ue_steps": ue_steps,
            "service_availability": float(group["connected"].mean()),
            "effective_esbps_mean": float(group["effective_esbps"].mean()),
            "connected_esbps_mean": float(group["connected_esbps"].mean()),
            "reward_mean_per_ue_step": float(group["reward_used"].mean()),
            "reward_mean_per_env_step": float(step_group["reward_mean"].mean()) if not step_group.empty else np.nan,
            "episode_return_step_mean_sum": float(step_group["reward_mean"].sum()) if not step_group.empty else np.nan,
            "cho_success_rate": float(cho_success / cho_attempts) if cho_attempts > 0 else np.nan,
            "cho_success_plus_failure_rate": float(cho_success / (cho_success + cho_failure)) if (cho_success + cho_failure) > 0 else np.nan,
            "directory": str(group["directory"].iloc[0]) if "directory" in group.columns else "",
        }
        for event in EVENT_COLUMNS:
            count = float(group[event].sum())
            row[f"{event}_count"] = count
            row[f"{event}_per_1000_ue_steps"] = count / max(ue_steps, 1) * 1000.0
        row["hof_per_1000_ue_steps"] = hof_count / max(ue_steps, 1) * 1000.0
        rows.append(row)

    summary = pd.DataFrame(rows)
    order = [
        "run_label", "dataset_name", "dataset_label", "dataset_id", "experiment", "algorithm", "case", "checkpoint_selection",
        "checkpoint_iteration", "checkpoint_best_iteration", "checkpoint_best_metric_value",
        "checkpoint_metric", "n_steps", "n_agents", "ue_steps",
        "service_availability", "effective_esbps_mean", "connected_esbps_mean",
        "cho_success_rate", "cho_success_plus_failure_rate",
        "reward_mean_per_ue_step", "reward_mean_per_env_step", "episode_return_step_mean_sum",
        "outage_count", "hof_count", "cho_success_count", "cho_failure_count",
        "invalid_action_count", "no_candidate_count", "preparation_changed_count",
    ]
    order = [c for c in order if c in summary.columns] + [c for c in summary.columns if c not in order]
    return summary[order].sort_values("run_label").reset_index(drop=True)


def rolling_mean(values: pd.Series, window: int) -> pd.Series:
    return pd.to_numeric(values, errors="coerce").rolling(window=window, min_periods=1).mean()


def plotly_figures(summary: pd.DataFrame, steps: pd.DataFrame, per_ue: pd.DataFrame, transitions: pd.DataFrame, rolling_window: int) -> List[Tuple[str, str, go.Figure]]:
    figs: List[Tuple[str, str, go.Figure]] = []

    # 01 KPI summary
    kpi_cols = [
        ("service_availability", "Service availability"),
        ("effective_esbps_mean", "Effective ES [bit/s/Hz]"),
        ("cho_success_rate", "CHO success rate"),
    ]
    kpi_available = [(c, n) for c, n in kpi_cols if c in summary.columns]
    if kpi_available:
        long = summary.melt(
            id_vars=["run_label", "algorithm", "case"],
            value_vars=[c for c, _ in kpi_available],
            var_name="metric",
            value_name="value",
        )
        label_map = {c: n for c, n in kpi_available}
        long["metric"] = long["metric"].map(label_map)
        fig = px.bar(long, x="metric", y="value", color="run_label", barmode="group", text_auto=".3f", hover_data=["algorithm", "case"], title="Physical KPI summary")
        fig.update_layout(height=650, xaxis_title="Metric", yaxis_title="Value", legend_title="Run")
        figs.append(("Physical KPI summary", "01_physical_kpis", fig))

    # 02 ES over time
    frames = []
    for label, g in steps.groupby("run_label"):
        h = g.sort_values("time_idx").copy()
        h["rolling_value"] = rolling_mean(h["effective_esbps_mean"], rolling_window)
        frames.append(h)
    if frames:
        df = pd.concat(frames, ignore_index=True)
        fig = px.line(df, x="time_idx", y="rolling_value", color="run_label", line_dash="case", hover_data=["algorithm", "case"], title=f"Effective spectral efficiency over time (outage = 0, rolling mean of {rolling_window} steps)")
        fig.update_layout(height=650, xaxis_title="Physical timestamp", yaxis_title="Effective spectral efficiency [bit/s/Hz]", legend_title="Run")
        figs.append(("Effective ES over time", "02_effective_es_over_time", fig))

    # 03 Availability over time
    frames = []
    for label, g in steps.groupby("run_label"):
        h = g.sort_values("time_idx").copy()
        h["rolling_value"] = rolling_mean(h["service_availability"], rolling_window)
        frames.append(h)
    if frames:
        df = pd.concat(frames, ignore_index=True)
        fig = px.line(df, x="time_idx", y="rolling_value", color="run_label", line_dash="case", hover_data=["algorithm", "case"], title=f"Service availability over time (rolling mean of {rolling_window} steps)")
        fig.update_yaxes(range=[0, 1.02])
        fig.update_layout(height=650, xaxis_title="Physical timestamp", yaxis_title="Service availability", legend_title="Run")
        figs.append(("Availability over time", "03_availability_over_time", fig))

    # 04 Cumulative events
    selected_events = ["outage", "hof", "cho_success", "cho_failure", "invalid_action", "no_candidate"]
    rows = []
    for label, g in steps.groupby("run_label"):
        h = g.sort_values("time_idx")
        for event in selected_events:
            col = f"{event}_count"
            if col not in h.columns:
                continue
            rows.append(pd.DataFrame({
                "time_idx": h["time_idx"].to_numpy(),
                "run_label": label,
                "case": h["case"].iloc[0],
                "algorithm": h["algorithm"].iloc[0],
                "event": EVENT_DISPLAY.get(event, event),
                "cumulative_count": pd.to_numeric(h[col], errors="coerce").fillna(0).cumsum().to_numpy(),
            }))
    if rows:
        df = pd.concat(rows, ignore_index=True)
        fig = px.line(df, x="time_idx", y="cumulative_count", color="run_label", line_dash="case", facet_row="event", title="Cumulative physical events", hover_data=["algorithm", "case"])
        fig.update_layout(height=max(800, 230 * df["event"].nunique()), legend_title="Run")
        fig.for_each_annotation(lambda a: a.update(text=a.text.replace("event=", "")))
        figs.append(("Cumulative events", "04_cumulative_events", fig))

    # 05 Event totals
    event_cols = ["outage", "hof", "cho_success", "cho_failure", "attach_failure", "forced_reconnect_failure", "invalid_action", "no_candidate", "preparation_changed"]
    rows = []
    for _, r in summary.iterrows():
        for event in event_cols:
            col = f"{event}_count"
            if col in summary.columns and not pd.isna(r.get(col)):
                rows.append({"run_label": r["run_label"], "case": r["case"], "algorithm": r["algorithm"], "event": EVENT_DISPLAY.get(event, event), "count": float(r[col])})
    if rows:
        df = pd.DataFrame(rows)
        fig = px.bar(df, x="event", y="count", color="run_label", barmode="group", text_auto=".3s", hover_data=["algorithm", "case"], title="Total physical events")
        fig.update_layout(height=700, xaxis_title="Event", yaxis_title="Count", legend_title="Run")
        figs.append(("Event totals", "05_event_totals", fig))

    # 06 Event rates
    rows = []
    for _, r in summary.iterrows():
        for event in ["outage", "hof", "invalid_action", "no_candidate", "cho_failure"]:
            col = f"{event}_per_1000_ue_steps"
            if col in summary.columns and not pd.isna(r.get(col)):
                rows.append({"run_label": r["run_label"], "case": r["case"], "algorithm": r["algorithm"], "event": EVENT_DISPLAY.get(event, event), "rate": float(r[col])})
    if rows:
        df = pd.DataFrame(rows)
        fig = px.bar(df, x="event", y="rate", color="run_label", barmode="group", text_auto=".2f", hover_data=["algorithm", "case"], title="Event rates per 1,000 UE-steps")
        fig.update_layout(height=700, xaxis_title="Event", yaxis_title="Events per 1,000 UE-steps", legend_title="Run")
        figs.append(("Event rates", "06_event_rates_per_1000_ue_steps", fig))

    # 07 UE-step ES distribution
    fig = px.violin(transitions, x="run_label", y="effective_esbps", color="run_label", box=True, points=False, hover_data=["algorithm", "case"], title="Effective spectral efficiency across UE-steps (outage samples equal zero)")
    fig.update_layout(height=700, xaxis_title="Run", yaxis_title="Effective spectral efficiency [bit/s/Hz]", showlegend=False)
    figs.append(("UE-step ES distribution", "07_effective_es_distribution", fig))

    # 08 Per-UE availability
    fig = px.box(per_ue, x="run_label", y="service_availability", color="run_label", points="all", hover_data=["agent", "algorithm", "case"], title="Per-UE service availability distribution")
    fig.update_yaxes(range=[0, 1.02])
    fig.update_layout(height=700, xaxis_title="Run", yaxis_title="Service availability", showlegend=False)
    figs.append(("Per-UE availability", "08_per_ue_availability", fig))

    # 09 Reward over time
    frames = []
    for label, g in steps.groupby("run_label"):
        h = g.sort_values("time_idx").copy()
        h["rolling_value"] = rolling_mean(h["reward_mean"], rolling_window)
        frames.append(h)
    if frames:
        df = pd.concat(frames, ignore_index=True)
        fig = px.line(df, x="time_idx", y="rolling_value", color="run_label", line_dash="case", hover_data=["algorithm", "case"], title=f"Reward over time (rolling mean of {rolling_window} steps)")
        fig.update_layout(height=650, xaxis_title="Physical timestamp", yaxis_title="Mean returned reward", legend_title="Run")
        figs.append(("Reward over time", "09_reward_over_time", fig))

    # 10 Reward component means
    reward_cols = [c for c in transitions.columns if c.startswith(REWARD_COMPONENT_PREFIX) and transitions[c].notna().any()]
    useful_reward_cols = [c for c in reward_cols if transitions[c].abs().sum(skipna=True) > 0]
    if useful_reward_cols:
        rows = []
        for run, g in transitions.groupby("run_label"):
            for col in useful_reward_cols:
                rows.append({"run_label": run, "component": col.replace(REWARD_COMPONENT_PREFIX, ""), "mean": float(pd.to_numeric(g[col], errors="coerce").mean())})
        df = pd.DataFrame(rows)
        fig = px.bar(df, x="component", y="mean", color="run_label", barmode="group", text_auto=".3f", title="Mean reward components by run")
        fig.update_layout(height=750, xaxis_title="Reward component", yaxis_title="Mean value", legend_title="Run")
        figs.append(("Reward component means", "10_reward_component_means", fig))

    # 11 Quantized action distribution
    action_col = "quantized_action_env" if "quantized_action_env" in transitions.columns else "action"
    if action_col in transitions.columns:
        df = transitions.dropna(subset=[action_col]).copy()
        df[action_col] = pd.to_numeric(df[action_col], errors="coerce")
        df = df.dropna(subset=[action_col])
        if not df.empty:
            counts = df.groupby(["run_label", action_col], as_index=False).size().rename(columns={"size": "count", action_col: "action"})
            counts["action"] = counts["action"].astype(int).astype(str)
            fig = px.bar(counts, x="action", y="count", color="run_label", barmode="group", title="Quantized/discrete action distribution")
            fig.update_layout(height=650, xaxis_title="Action index", yaxis_title="Count", legend_title="Run")
            figs.append(("Action distribution", "11_quantized_action_distribution", fig))

    # 12 Raw continuous action distribution
    if "raw_action_env" in transitions.columns:
        df = transitions.dropna(subset=["raw_action_env"]).copy()
        df["raw_action_env"] = pd.to_numeric(df["raw_action_env"], errors="coerce")
        df = df.dropna(subset=["raw_action_env"])
        if not df.empty and df["raw_action_env"].between(-1.001, 1.001).any():
            fig = px.histogram(df, x="raw_action_env", color="run_label", barmode="overlay", nbins=40, opacity=0.6, title="Raw action distribution")
            fig.update_layout(height=650, xaxis_title="Raw action value", yaxis_title="Count", legend_title="Run")
            figs.append(("Raw action distribution", "12_raw_action_distribution", fig))

    return figs


def save_plotly_outputs(figures: Sequence[Tuple[str, str, go.Figure]], summary: pd.DataFrame, output_dir: Path) -> None:
    html_dir = output_dir / "figures_html"
    html_dir.mkdir(parents=True, exist_ok=True)
    for _, filename, fig in figures:
        fig.write_html(html_dir / f"{filename}.html", include_plotlyjs="cdn", full_html=True)

    summary_html = summary.to_html(index=False, float_format=lambda x: f"{x:.6g}", classes="summary-table")
    blocks = []
    for idx, (title, _filename, fig) in enumerate(figures):
        blocks.append(
            f"<section><h2>{html.escape(title)}</h2>" +
            pio.to_html(fig, include_plotlyjs="cdn" if idx == 0 else False, full_html=False) +
            "</section>"
        )
    dashboard = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>ILCHO evaluation dashboard</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 24px; max-width: 1900px; }}
section {{ margin-bottom: 56px; }}
.summary-table {{ border-collapse: collapse; width: 100%; display: block; overflow-x: auto; font-size: 13px; }}
.summary-table th, .summary-table td {{ border: 1px solid #ccc; padding: 6px 8px; white-space: nowrap; }}
.note {{ border: 1px solid #ccc; padding: 12px; margin-bottom: 24px; background: #fafafa; }}
</style>
</head>
<body>
<h1>ILCHO evaluation dashboard</h1>
<div class="note">
All physical KPIs in this dashboard are recomputed from transitions.csv. Effective spectral efficiency assigns zero to outage/disconnected UE-steps. Sweep evaluations keep their experiment/checkpoint metadata in the summary table.
</div>
<h2>Summary</h2>
{summary_html}
{''.join(blocks)}
</body>
</html>
"""
    (output_dir / "dashboard.html").write_text(dashboard, encoding="utf-8")


def _safe_filename_label(label: str) -> str:
    return str(label).replace(" - ", "\n")


def _boxplot_compat(ax, groups, labels, **kwargs):
    """Boxplot helper compatible with both old and new Matplotlib versions.

    Matplotlib 3.9+ renamed the `labels` argument to `tick_labels`.
    Older versions still expect `labels`.
    """
    try:
        return ax.boxplot(groups, tick_labels=labels, **kwargs)
    except TypeError as error:
        # Compatibility fallback for Matplotlib versions that do not know
        # `tick_labels`.
        if "tick_labels" not in str(error):
            raise
        return ax.boxplot(groups, labels=labels, **kwargs)


def matplotlib_save(fig, path: Path, all_pdf: Optional[PdfPages] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    if all_pdf is not None:
        all_pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def save_matplotlib_pdfs(summary: pd.DataFrame, steps: pd.DataFrame, per_ue: pd.DataFrame, transitions: pd.DataFrame, output_dir: Path, rolling_window: int) -> None:
    pdf_dir = output_dir / "figures_pdf"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    combined_path = pdf_dir / "all_figures.pdf"

    labels = list(summary["run_label"])
    x = np.arange(len(labels))

    with PdfPages(combined_path) as pdf:
        # 01 KPI summary
        metrics = [
            ("service_availability", "Availability"),
            ("effective_esbps_mean", "Effective ES"),
            ("cho_success_rate", "CHO success rate"),
        ]
        fig, axes = plt.subplots(1, len(metrics), figsize=(5.5 * len(metrics), 5.0))
        if len(metrics) == 1:
            axes = [axes]
        for ax, (col, title) in zip(axes, metrics):
            vals = pd.to_numeric(summary.get(col, pd.Series(np.nan, index=summary.index)), errors="coerce")
            ax.bar(x, vals)
            ax.set_title(title)
            ax.set_xticks(x)
            ax.set_xticklabels([_safe_filename_label(v) for v in labels], rotation=35, ha="right")
            ax.grid(axis="y", alpha=0.3)
        fig.suptitle("Physical KPI summary")
        matplotlib_save(fig, pdf_dir / "01_physical_kpis.pdf", pdf)

        # 02 ES over time
        fig, ax = plt.subplots(figsize=(12, 6))
        for label, g in steps.groupby("run_label"):
            h = g.sort_values("time_idx")
            ax.plot(h["time_idx"], rolling_mean(h["effective_esbps_mean"], rolling_window), label=label)
        ax.set_title(f"Effective spectral efficiency over time (rolling mean of {rolling_window} steps)")
        ax.set_xlabel("Physical timestamp")
        ax.set_ylabel("Effective ES [bit/s/Hz]")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        matplotlib_save(fig, pdf_dir / "02_effective_es_over_time.pdf", pdf)

        # 03 Availability over time
        fig, ax = plt.subplots(figsize=(12, 6))
        for label, g in steps.groupby("run_label"):
            h = g.sort_values("time_idx")
            ax.plot(h["time_idx"], rolling_mean(h["service_availability"], rolling_window), label=label)
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(f"Service availability over time (rolling mean of {rolling_window} steps)")
        ax.set_xlabel("Physical timestamp")
        ax.set_ylabel("Availability")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        matplotlib_save(fig, pdf_dir / "03_availability_over_time.pdf", pdf)

        # 04 Cumulative events
        selected_events = ["outage", "hof", "cho_success", "cho_failure", "invalid_action", "no_candidate"]
        fig, axes = plt.subplots(len(selected_events), 1, figsize=(12, max(3.0 * len(selected_events), 6)), sharex=True)
        if len(selected_events) == 1:
            axes = [axes]
        for ax, event in zip(axes, selected_events):
            col = f"{event}_count"
            for label, g in steps.groupby("run_label"):
                h = g.sort_values("time_idx")
                if col in h.columns:
                    ax.plot(h["time_idx"], pd.to_numeric(h[col], errors="coerce").fillna(0).cumsum(), label=label)
            ax.set_ylabel(EVENT_DISPLAY.get(event, event))
            ax.grid(True, alpha=0.3)
        axes[0].set_title("Cumulative physical events")
        axes[-1].set_xlabel("Physical timestamp")
        axes[0].legend(fontsize=8)
        matplotlib_save(fig, pdf_dir / "04_cumulative_events.pdf", pdf)

        # 05 Event totals
        event_cols = ["outage", "hof", "cho_success", "cho_failure", "attach_failure", "forced_reconnect_failure", "invalid_action", "no_candidate", "preparation_changed"]
        total_rows = []
        for event in event_cols:
            col = f"{event}_count"
            if col in summary.columns:
                total_rows.append((EVENT_DISPLAY.get(event, event), pd.to_numeric(summary[col], errors="coerce").to_numpy()))
        if total_rows:
            fig, ax = plt.subplots(figsize=(13, 6))
            width = 0.8 / max(len(labels), 1)
            pos = np.arange(len(total_rows))
            for i, label in enumerate(labels):
                ax.bar(pos + (i - (len(labels)-1)/2) * width, [vals[i] for _, vals in total_rows], width=width, label=label)
            ax.set_xticks(pos)
            ax.set_xticklabels([name for name, _ in total_rows], rotation=35, ha="right")
            ax.set_title("Total physical events")
            ax.set_ylabel("Count")
            ax.grid(axis="y", alpha=0.3)
            ax.legend(fontsize=8)
            matplotlib_save(fig, pdf_dir / "05_event_totals.pdf", pdf)

        # 06 Event rates
        rate_events = ["outage", "hof", "invalid_action", "no_candidate", "cho_failure"]
        rate_rows = []
        for event in rate_events:
            col = f"{event}_per_1000_ue_steps"
            if col in summary.columns:
                rate_rows.append((EVENT_DISPLAY.get(event, event), pd.to_numeric(summary[col], errors="coerce").to_numpy()))
        if rate_rows:
            fig, ax = plt.subplots(figsize=(12, 6))
            width = 0.8 / max(len(labels), 1)
            pos = np.arange(len(rate_rows))
            for i, label in enumerate(labels):
                ax.bar(pos + (i - (len(labels)-1)/2) * width, [vals[i] for _, vals in rate_rows], width=width, label=label)
            ax.set_xticks(pos)
            ax.set_xticklabels([name for name, _ in rate_rows], rotation=35, ha="right")
            ax.set_title("Event rates per 1,000 UE-steps")
            ax.set_ylabel("Events per 1,000 UE-steps")
            ax.grid(axis="y", alpha=0.3)
            ax.legend(fontsize=8)
            matplotlib_save(fig, pdf_dir / "06_event_rates_per_1000_ue_steps.pdf", pdf)

        # 07 Effective ES distribution. Use boxplot instead of violin in PDF
        # because matplotlib violin can be very slow on large UE-step datasets.
        groups = [g["effective_esbps"].dropna().to_numpy() for _, g in transitions.groupby("run_label")]
        group_labels = [label for label, _ in transitions.groupby("run_label")]
        fig, ax = plt.subplots(figsize=(12, 6))
        _boxplot_compat(ax, groups, [_safe_filename_label(v) for v in group_labels], showmeans=True, showfliers=False)
        ax.set_title("Effective ES distribution across UE-steps (outage = 0)")
        ax.set_ylabel("Effective ES [bit/s/Hz]")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.3)
        matplotlib_save(fig, pdf_dir / "07_effective_es_distribution.pdf", pdf)

        # 08 Per-UE availability
        groups = [g["service_availability"].dropna().to_numpy() for _, g in per_ue.groupby("run_label")]
        group_labels = [label for label, _ in per_ue.groupby("run_label")]
        fig, ax = plt.subplots(figsize=(12, 6))
        _boxplot_compat(ax, groups, [_safe_filename_label(v) for v in group_labels], showmeans=True)
        ax.set_ylim(-0.02, 1.02)
        ax.set_title("Per-UE availability distribution")
        ax.set_ylabel("Availability")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.3)
        matplotlib_save(fig, pdf_dir / "08_per_ue_availability.pdf", pdf)

        # 09 Reward over time
        fig, ax = plt.subplots(figsize=(12, 6))
        for label, g in steps.groupby("run_label"):
            h = g.sort_values("time_idx")
            ax.plot(h["time_idx"], rolling_mean(h["reward_mean"], rolling_window), label=label)
        ax.set_title(f"Reward over time (rolling mean of {rolling_window} steps)")
        ax.set_xlabel("Physical timestamp")
        ax.set_ylabel("Mean returned reward")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        matplotlib_save(fig, pdf_dir / "09_reward_over_time.pdf", pdf)

        # 10 Reward component means
        reward_cols = [c for c in transitions.columns if c.startswith(REWARD_COMPONENT_PREFIX) and transitions[c].notna().any() and transitions[c].abs().sum(skipna=True) > 0]
        if reward_cols:
            comp_labels = [c.replace(REWARD_COMPONENT_PREFIX, "") for c in reward_cols]
            fig, ax = plt.subplots(figsize=(max(12, 0.6 * len(comp_labels)), 6))
            width = 0.8 / max(len(labels), 1)
            pos = np.arange(len(comp_labels))
            for i, label in enumerate(labels):
                g = transitions[transitions["run_label"].eq(label)]
                vals = [pd.to_numeric(g[c], errors="coerce").mean() for c in reward_cols]
                ax.bar(pos + (i - (len(labels)-1)/2) * width, vals, width=width, label=label)
            ax.set_xticks(pos)
            ax.set_xticklabels(comp_labels, rotation=45, ha="right")
            ax.set_title("Mean reward components")
            ax.set_ylabel("Mean value")
            ax.grid(axis="y", alpha=0.3)
            ax.legend(fontsize=8)
            matplotlib_save(fig, pdf_dir / "10_reward_component_means.pdf", pdf)

        # 11 Action distribution
        action_col = "quantized_action_env" if "quantized_action_env" in transitions.columns else "action"
        if action_col in transitions.columns:
            fig, ax = plt.subplots(figsize=(12, 6))
            action_values = sorted(pd.to_numeric(transitions[action_col], errors="coerce").dropna().astype(int).unique())
            width = 0.8 / max(len(labels), 1)
            pos = np.arange(len(action_values))
            for i, label in enumerate(labels):
                g = transitions[transitions["run_label"].eq(label)]
                counts = pd.to_numeric(g[action_col], errors="coerce").dropna().astype(int).value_counts()
                vals = [counts.get(a, 0) for a in action_values]
                ax.bar(pos + (i - (len(labels)-1)/2) * width, vals, width=width, label=label)
            ax.set_xticks(pos)
            ax.set_xticklabels([str(a) for a in action_values])
            ax.set_title("Quantized/discrete action distribution")
            ax.set_xlabel("Action index")
            ax.set_ylabel("Count")
            ax.grid(axis="y", alpha=0.3)
            ax.legend(fontsize=8)
            matplotlib_save(fig, pdf_dir / "11_quantized_action_distribution.pdf", pdf)

        # 12 Raw action distribution
        if "raw_action_env" in transitions.columns:
            raw = transitions.dropna(subset=["raw_action_env"]).copy()
            raw["raw_action_env"] = pd.to_numeric(raw["raw_action_env"], errors="coerce")
            raw = raw.dropna(subset=["raw_action_env"])
            if not raw.empty:
                fig, ax = plt.subplots(figsize=(12, 6))
                for label, g in raw.groupby("run_label"):
                    ax.hist(g["raw_action_env"], bins=40, alpha=0.45, label=label)
                ax.set_title("Raw action distribution")
                ax.set_xlabel("Raw action")
                ax.set_ylabel("Count")
                ax.grid(axis="y", alpha=0.3)
                ax.legend(fontsize=8)
                matplotlib_save(fig, pdf_dir / "12_raw_action_distribution.pdf", pdf)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation-root", type=Path, default=Path("results/evaluation"), help="Path to results/evaluation, results/evaluation/rllib_ppo_sweeps, results/evaluation/rllib_ppo_sweeps_multi_dataset, or to an evaluation.zip file.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/evaluation/clean_dashboard"))
    parser.add_argument("--rolling-window", type=int, default=20)
    parser.add_argument("--label-mode", choices=("auto", "compact", "full", "legacy"), default="auto", help="How run names are displayed. Use compact/full for sweep evaluations; legacy reproduces the old PPO - Case labels.")
    parser.add_argument("--run-filter", default=None, help="Optional regex over run label, experiment name, dataset, case, algorithm, or directory.")
    parser.add_argument("--dataset-filter", default=None, help="Optional regex over dataset name/id/path, e.g. '20|40|100'.")
    parser.add_argument("--datasets", nargs="+", default=None, help="Optional dataset filter. Accepts names like resultsns3_80 or numeric ids like 80.")
    parser.add_argument("--cases", nargs="+", default=None, choices=list(CASE_DISPLAY.keys()), help="Optional case filter, e.g. --cases proposed continuous paper.")
    parser.add_argument("--no-pdf", action="store_true", help="Do not create PDF figures.")
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.rolling_window <= 0:
        raise ValueError("--rolling-window must be positive")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    root = _prepare_evaluation_root(args.evaluation_root, output_dir)

    runs = load_runs(
        root,
        label_mode=args.label_mode,
        run_filter=args.run_filter,
        cases=args.cases,
        dataset_filter=args.dataset_filter,
        datasets=args.datasets,
    )
    transitions = pd.concat([run.transitions for run in runs], ignore_index=True)
    # `directory` is already attached per row by normalize_transition_dataframe.

    steps = build_steps(transitions)
    per_ue = build_per_ue(transitions)
    summary = build_summary(transitions, steps)

    transitions.to_csv(output_dir / "normalized_transitions.csv", index=False)
    steps.to_csv(output_dir / "normalized_steps.csv", index=False)
    per_ue.to_csv(output_dir / "normalized_per_ue.csv", index=False)
    summary.to_csv(output_dir / "comparison_summary.csv", index=False)

    figures = plotly_figures(summary, steps, per_ue, transitions, args.rolling_window)
    save_plotly_outputs(figures, summary, output_dir)

    if not args.no_pdf:
        save_matplotlib_pdfs(summary, steps, per_ue, transitions, output_dir, args.rolling_window)

    metadata = {
        "evaluation_root": str(root),
        "output_dir": str(output_dir),
        "runs": [
            {
                "label": run.spec.label,
                "experiment": run.spec.experiment,
                "dataset_name": run.spec.dataset_name,
                "dataset_label": run.spec.dataset_label,
                "dataset_id": run.spec.dataset_id,
                "algorithm": run.spec.algorithm,
                "case": run.spec.case,
                "checkpoint_selection": run.spec.checkpoint_selection,
                "checkpoint_iteration": run.spec.checkpoint_iteration,
                "checkpoint_best_iteration": run.spec.checkpoint_best_iteration,
                "checkpoint_best_metric_value": run.spec.checkpoint_best_metric_value,
                "checkpoint_metric": run.spec.checkpoint_metric,
                "directory": str(run.spec.directory),
            }
            for run in runs
        ],
        "figures": [{"title": title, "filename": filename} for title, filename, _ in figures],
    }
    (output_dir / "plot_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Included runs:")
    for run in runs:
        dataset_text = f" dataset={run.spec.dataset_name}" if run.spec.dataset_name else ""
        print(f"  - {run.spec.label}{dataset_text}: {run.spec.directory}")
    print("\nSummary:")
    print(summary.to_string(index=False))
    print(f"\nDashboard: {output_dir / 'dashboard.html'}")
    print(f"HTML figures: {output_dir / 'figures_html'}")
    if not args.no_pdf:
        print(f"PDF figures: {output_dir / 'figures_pdf'}")

    if args.show:
        webbrowser.open((output_dir / "dashboard.html").as_uri())


if __name__ == "__main__":
    main()