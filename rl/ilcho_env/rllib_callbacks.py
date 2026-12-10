"""Episode-level physical metrics for RLlib's old API stack."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict

import numpy as np
from ray.rllib.algorithms.callbacks import DefaultCallbacks


_BOOLEAN_METRICS = (
    "preparation_changed",
    "preparation_cancelled",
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
    "prepared_target_expired",
)

_REWARD_COMPONENTS = (
    # Current choEnvironment names.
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
    # Legacy names kept readable for older experiment results.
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

_ACTION_MASK_METRICS = (
    "action_mask_valid_count",
    "action_mask_accessible_count",
    "action_mask_load_blocked_count",
    "action_mask_load_blocked_fraction",
    "action_mask_valid_fraction",
    "action_mask_fallback",
)


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if np.isfinite(value) else default


class ILCHOMetricsCallbacks(DefaultCallbacks):
    """Aggregate CHO, service, action and reward-component metrics per episode."""

    def on_episode_start(self, *, episode, **kwargs):
        episode.user_data["counts"] = defaultdict(float)
        episode.user_data["serving_es_sum"] = 0.0
        episode.user_data["serving_es_count"] = 0
        episode.user_data["ue_steps"] = 0
        episode.user_data["reward_component_sums"] = defaultdict(float)
        episode.user_data["reward_component_counts"] = defaultdict(int)
        episode.user_data["continuous_action_sum"] = 0.0
        episode.user_data["continuous_action_count"] = 0
        episode.user_data["quantized_action_sum"] = 0.0
        episode.user_data["quantized_action_count"] = 0
        episode.user_data["action_mask_sums"] = defaultdict(float)
        episode.user_data["action_mask_counts"] = defaultdict(int)

    def on_episode_step(self, *, episode, **kwargs):
        counts = episode.user_data["counts"]
        component_sums: Dict[str, float] = episode.user_data["reward_component_sums"]
        component_counts: Dict[str, int] = episode.user_data["reward_component_counts"]
        mask_sums: Dict[str, float] = episode.user_data["action_mask_sums"]
        mask_counts: Dict[str, int] = episode.user_data["action_mask_counts"]

        for agent_id in episode.get_agents():
            info = episode.last_info_for(agent_id)
            if not isinstance(info, dict):
                continue

            episode.user_data["ue_steps"] += 1
            for key in _BOOLEAN_METRICS:
                counts[key] += float(bool(info.get(key, False)))

            if info.get("serving_sat") is not None:
                episode.user_data["serving_es_sum"] += _as_float(
                    info.get("serving_esbps", 0.0)
                )
                episode.user_data["serving_es_count"] += 1

            for key in _ACTION_MASK_METRICS:
                if key in info:
                    mask_sums[key] += _as_float(info[key])
                    mask_counts[key] += 1

            reward_components = info.get("reward_components")
            if isinstance(reward_components, dict):
                for key in _REWARD_COMPONENTS:
                    if key in reward_components:
                        component_sums[key] += _as_float(reward_components[key])
                        component_counts[key] += 1

            raw_action = info.get("raw_action")
            if raw_action is not None:
                # raw_action can be a scalar or a one-element array/list.
                if isinstance(raw_action, (list, tuple)) and raw_action:
                    raw_action = raw_action[0]
                episode.user_data["continuous_action_sum"] += _as_float(raw_action)
                episode.user_data["continuous_action_count"] += 1

            quantized_action = info.get("quantized_action")
            if quantized_action is not None:
                episode.user_data["quantized_action_sum"] += _as_float(quantized_action)
                episode.user_data["quantized_action_count"] += 1

    def on_episode_end(self, *, episode, **kwargs):
        counts = episode.user_data["counts"]
        ue_steps = max(int(episode.user_data["ue_steps"]), 1)

        for key, value in counts.items():
            episode.custom_metrics[f"{key}_count"] = value
            episode.custom_metrics[f"{key}_rate"] = value / ue_steps

        episode.custom_metrics["serving_esbps_mean"] = (
            episode.user_data["serving_es_sum"]
            / max(episode.user_data["serving_es_count"], 1)
        )
        episode.custom_metrics["service_availability"] = (
            1.0 - counts["outage"] / ue_steps
        )
        attempts = max(counts["cho_execution_attempt"], 1.0)
        episode.custom_metrics["cho_success_rate"] = counts["cho_success"] / attempts

        mask_sums = episode.user_data["action_mask_sums"]
        mask_counts = episode.user_data["action_mask_counts"]
        for key in _ACTION_MASK_METRICS:
            if mask_counts[key] > 0:
                episode.custom_metrics[f"mask/{key}_mean"] = (
                    mask_sums[key] / mask_counts[key]
                )

        component_sums = episode.user_data["reward_component_sums"]
        component_counts = episode.user_data["reward_component_counts"]
        for key in _REWARD_COMPONENTS:
            if component_counts[key] > 0:
                episode.custom_metrics[f"reward_components/{key}_mean"] = (
                    component_sums[key] / component_counts[key]
                )

        if episode.user_data["continuous_action_count"] > 0:
            episode.custom_metrics["actions/raw_action_mean"] = (
                episode.user_data["continuous_action_sum"]
                / episode.user_data["continuous_action_count"]
            )
        if episode.user_data["quantized_action_count"] > 0:
            episode.custom_metrics["actions/quantized_action_mean"] = (
                episode.user_data["quantized_action_sum"]
                / episode.user_data["quantized_action_count"]
            )
