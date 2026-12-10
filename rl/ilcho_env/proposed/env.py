"""Environment configured for the proposed CHO formulation."""
from __future__ import annotations

from typing import Any, Mapping

import pandas as pd

from ..ilcho_env import choEnvironment


class ProposedCHOEnvironment(choEnvironment):
    """CHO environment supporting compact/full and discrete/continuous variants."""

    def __init__(self, df: pd.DataFrame, config: Mapping[str, Any], profile):
        config = dict(config)
        observation_type = (
            "all_features" if profile.type_env == "full" else profile.type_env
        )
        action_type = "continuous" if profile.use_continuous_actions else "discrete"
        super().__init__(
            df=df,
            env_config={
                "n_candidates_per_ue": int(config.get("n_candidates", 15)),
                "max_channels_per_sat": int(config.get("max_channels_per_sat", 8)),
                "load_balance_threshold": float(
                    config.get("load_ratio_invalid_threshold", 0.70)
                ),
                "distance_offset_m": float(config.get("distance_offset_m", 50_000.0)),
                "ranked_type": str(config.get("candidate_order", "distance")),
                "time_col": str(config.get("time_col", "timestamp")),
            },
            agent_config={
                "flatten_obs": bool(config.get("flatten_obs", True)),
                "normalize": bool(config.get("normalize", True)),
                "using_lb_at_mask": bool(config.get("using_lb_at_mask", True)),
                "persistent_preparation": bool(
                    config.get("persistent_preparation", True)
                ),
                "reward_scope": str(config.get("reward_scope", profile.reward_scope)),
                "observation_space_type": observation_type,
                "action_space_type": action_type,
                "zero_es_on_hof": bool(config.get("zero_es_on_hof", True)),
            },
            reward_config={
                "reward_scheme": "proposed",
                "params": {
                    "es_reward_max": float(config.get("es_reward_max", 7.0)),
                    "es_reward_weight": float(config.get("es_reward_weight", 0.1887)),
                    "ho_gain_weight": float(config.get("ho_gain_weight", 0.0943)),
                    "min_ho_gain": float(config.get("min_ho_gain", 0.20)),
                    "ho_cost": float(config.get("ho_cost", 0.10)),
                    "rescue_bonus": float(config.get("rescue_bonus", 0.70)),
                    "hof_cost": float(config.get("hof_cost", 0.1887)),
                    "outage_cost": float(config.get("outage_cost", 0.3774)),
                    "invalid_action_cost": float(
                        config.get("invalid_action_cost", 0.0943)
                    ),
                },
            },
        )
        self.training_case = profile.name
        self.use_action_mask = profile.use_action_mask
        self.case_profile = {
            "name": profile.name,
            "type_env": profile.type_env,
            "use_action_mask": profile.use_action_mask,
            "reward_mode": profile.reward_mode,
            "reward_scope": profile.reward_scope,
            "use_continuous_actions": profile.use_continuous_actions,
        }
