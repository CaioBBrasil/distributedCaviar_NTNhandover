"""Ambiente multiagente simplificado para Conditional Handover (CHO).

Visão geral
------------
Cada agente representa um UE e escolhe, a cada timestamp, a posição de um
satélite no ranking de candidatos. A ação prepara um alvo de CHO; a execução
do handover é avaliada no timestamp seguinte, junto com capacidade, outage e
reward.

Organização da classe
---------------------
1. configuração e estado do ambiente;
2. API ParallelEnv (``reset`` e ``step``);
3. dados do timestamp e ranking de candidatos;
4. funções auxiliares de ação, enlace, carga e capacidade;
5. máscaras, observações e espaços;
6. configuração e cálculo de reward;
7. preparação do dataset, normalização e integração com EPyMARL.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from gymnasium import spaces
from pettingzoo import ParallelEnv


class choEnvironment(ParallelEnv):
    """
    One agent = one UE.
    One step = one simulation timestamp.
    One action = one candidate rank.

    State kept by the environment:
        current_association_ue[ue] -> serving satellite
        current_preparation_ue[ue] -> persistent prepared CHO target
        sat_load[sat]              -> number of connected UEs

    For each transition t -> t+1:
        1. observation(t) is used to select/update the prepared target;
        2. the environment advances to timestamp t+1;
        3. CHO executes at t+1 if d_target < d_serving - distance_offset_m;
        4. simultaneous executions are resolved by satellite capacity at t+1;
        5. failed normal CHO is HOF;
        6. reward and returned observation use the resulting state at t+1.
    """

    metadata = {"name": "simplified_cho_environment_v1", "render_modes": []}

    def __init__(
        self,
        df: pd.DataFrame,
        env_config: dict,
        agent_config: dict,
        reward_config: dict,
    ):
        super().__init__()

        # Configuração da simulação e do ranking.
        self.df = df.copy()
        self.time_col = str(env_config.get("time_col", "timestamp"))
        self.n_candidates_per_ue = int(env_config.get("n_candidates_per_ue", 5))
        self.max_channels_per_sat = int(env_config.get("max_channels_per_sat", 8))
        self.distance_offset_m = float(env_config.get("distance_offset_m", 0.0))
        self.ranked_type = str(env_config.get("ranked_type", "distance"))
        self.load_balance_threshold = float(
            env_config.get("load_balance_threshold", 0.70)
        )
        if self.n_candidates_per_ue <= 0:
            raise ValueError("n_candidates_per_ue must be greater than zero")
        if self.max_channels_per_sat <= 0:
            raise ValueError("max_channels_per_sat must be greater than zero")

        # Configuração da interface exposta ao agente.
        self.using_flatten_obs = bool(agent_config.get("flatten_obs", True))
        self.normalize = bool(agent_config.get("normalize", True))
        self.using_lb_at_mask = bool(agent_config.get("using_lb_at_mask", True))
        self.reward_scope = str(agent_config.get("reward_scope", "global"))
        self.action_space_type = agent_config.get("action_space_type", "discrete")
        if self.reward_scope not in {"global", "individual"}:
            raise ValueError("reward_scope must be 'global' or 'individual'")
        if not 0.0 <= self.load_balance_threshold <= 1.0:
            raise ValueError("load_balance_threshold must be in [0, 1]")

        self.zero_es_on_hof = bool(agent_config.get("zero_es_on_hof", True))
        self.unavailable_target_is_hof = bool(
            agent_config.get("unavailable_target_is_hof", False)
        )
        self.force_reconnect_on_serving_loss = bool(
            agent_config.get("force_reconnect_on_serving_loss", True)
        )
        self.persistent_preparation = bool(
            agent_config.get("persistent_preparation", True)
        )

        self._validate_dataframe()
        self._add_delta_distance()

        self.timestamps = sorted(self.df[self.time_col].unique())
        self.ue_names = self.df["ue_name"].astype(str).drop_duplicates().tolist()
        self.possible_agents = list(self.ue_names)
        self.agents = list(self.possible_agents)
        self.n_users = len(self.possible_agents)

        feature_sets = {
            "paper": ["distance_m", "rvt_s", "channels_used", "candidate_rank"],
            "compact_cho": [
                "is_accessible",
                "load_ratio",
                "delta_distance_m",
                "is_serving",
                "is_prepared_target",
            ],
            "all_features": [
                "esbps",
                "distance_m",
                "delta_distance_m",
                "rvt_s",
                "elevation_deg",
                "load_ratio",
                "is_serving",
                "is_prepared_target",
                "is_accessible",
            ],
        }
        obs_type = agent_config.get("observation_space_type", "compact_cho")
        if obs_type not in feature_sets:
            raise ValueError(f"Unknown observation_space_type={obs_type!r}")
        self.observation_space_type = str(obs_type)
        self.evaluated_features = feature_sets[obs_type]
        self.n_features = len(self.evaluated_features)

        self.reward_scheme = reward_config["reward_scheme"]
        self.reward_params = reward_config.get("params", {})

        # Reward possui configuração própria, separada da interface do agente.
        self._setup_reward()

        self._build_normalization_stats()
        self._set_spaces()

        # Timestamp and ranking indexes are immutable during an episode. Keep
        # them ready so every step does not scan and sort the full dataframe.
        self._timestamp_indices = self.df.groupby(
            self.time_col, sort=False
        ).indices
        self._ranked_candidates = self._precompute_ranked_candidates()
        self._candidate_timestamp_indices = self._ranked_candidates.groupby(
            self.time_col, sort=False
        ).indices

        self.actual_time_idx = 0
        self.actual_timestamp = self.timestamps[0]
        self.actual_df = pd.DataFrame()
        self.candidate_df = pd.DataFrame()

        self.current_association_ue: Dict[str, Optional[str]] = {}
        self.current_preparation_ue: Dict[str, Optional[str]] = {}
        self.sat_load = Counter()
        self.actual_dict_masks: Dict[str, np.ndarray] = {}
        self.action_mask_diagnostics: Dict[str, Dict[str, Any]] = {}
        self.last_reward_components: Dict[str, Dict[str, float]] = {}
        self._link_rows: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._candidate_rows_by_ue: Dict[str, List[Dict[str, Any]]] = {}
        self._candidate_rows_by_rank: Dict[Tuple[str, int], Dict[str, Any]] = {}
        self._observation_cache: Optional[Dict[str, np.ndarray]] = None
        self._global_state_cache: Optional[np.ndarray] = None

        # Public compatibility attributes used by the existing ILCHO wrappers.
        # A transition consumes two timestamps (decision at t, result at t+1),
        # hence this environment has len(timestamps) - 1 physical steps.
        self.episode_limit = max(len(self.timestamps) - 1, 0)
        self.training_case: Optional[str] = None
        self.use_action_mask = self.using_lb_at_mask
        self.case_profile: Dict[str, Any] = {}

        self._update_current_data()

    # ------------------------------------------------------------------
    # PettingZoo API
    # ------------------------------------------------------------------

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        self.np_random = np.random.default_rng(seed)
        self.agents = list(self.possible_agents)

        self.actual_time_idx = 0
        self.actual_timestamp = self.timestamps[0]
        self._update_current_data()

        self._initialize_serving()
        self._invalidate_observation_cache()
        self._generate_action_mask()
        self.last_reward_components = {}

        return self._get_all_observations(), self._get_all_infos()

    def step(self, actions: Dict[str, Any]):
        if not self.agents:
            return {}, {}, {}, {}, {}

        agents = list(self.agents)

        # The action is chosen from observation(t).
        decision_time = self.actual_timestamp
        decision_idx = self.actual_time_idx
        serving_before = dict(self.current_association_ue)
        prepared_before = dict(self.current_preparation_ue)

        selected_target = {a: None for a in agents}
        invalid_action = {a: False for a in agents}
        no_candidate = {a: False for a in agents}
        preparation_changed = {a: False for a in agents}
        preparation_cancelled = {a: False for a in agents}
        prepared_expired = {a: False for a in agents}
        execution_type = {a: "none" for a in agents}
        execution_result = {a: "none" for a in agents}
        execution_failure_reason = {a: None for a in agents}
        hof_reason = {a: None for a in agents}
        execution_target: Dict[str, str] = {}
        d_target = {a: None for a in agents}
        d_serving = {a: None for a in agents}
        action_used = {}
        raw_action_used = {}

        # 1) At time t, the action only selects/updates the persistent
        #    prepared CHO target. Action validity is therefore checked with
        #    the candidate set and load observed at time t.
        for agent in agents:
            raw_action = actions.get(agent, 0)
            action = self._parse_action(raw_action)
            raw_action_used[agent] = raw_action
            action_used[agent] = action
            candidate = self._get_candidate(agent, action)
            has_valid = self._has_selectable_candidate(agent)
            no_candidate[agent] = not has_valid

            if candidate is not None and self._candidate_is_selectable(agent, candidate):
                target = str(candidate["gnb_name"])
                selected_target[agent] = target
                if target == serving_before[agent]:
                    # Selecting the current serving satellite is the explicit
                    # no-op: remain connected and cancel any pending CHO.
                    preparation_cancelled[agent] = prepared_before[agent] is not None
                    preparation_changed[agent] = preparation_cancelled[agent]
                    self.current_preparation_ue[agent] = None
                else:
                    preparation_changed[agent] = target != prepared_before[agent]
                    self.current_preparation_ue[agent] = target
            elif has_valid:
                # Invalid action keeps the previously prepared target.
                invalid_action[agent] = True

        # 2) The physical network evolves to t+1 before the consequence of
        #    action(t) is evaluated.
        next_idx = decision_idx + 1
        if next_idx >= len(self.timestamps):
            # Normally this branch is unreachable because the environment is
            # terminated when the last timestamp is returned.
            terminations = {a: True for a in agents}
            truncations = {a: False for a in agents}
            observations = {
                a: np.zeros(self.observation_spaces[a].shape, dtype=np.float32)
                for a in agents
            }
            infos = {
                a: {
                    "decision_timestamp": decision_time,
                    "decision_time_idx": decision_idx,
                    "timestamp": decision_time,
                    "time_idx": decision_idx,
                    "action": action_used[a],
                    "terminal_without_next_timestamp": True,
                }
                for a in agents
            }
            self.agents = []
            return observations, {a: 0.0 for a in agents}, terminations, truncations, infos

        self.actual_time_idx = next_idx
        self.actual_timestamp = self.timestamps[next_idx]
        self._update_current_data()

        result_time = self.actual_timestamp
        result_idx = self.actual_time_idx

        # 3) At t+1, validate the persistent target and evaluate the CHO
        #    execution condition using the new physical measurements.
        for agent in agents:
            target = self.current_preparation_ue.get(agent)
            serving = self.current_association_ue.get(agent)

            if target is None:
                continue

            target_accessible = self._is_sat_selectable(agent, target)
            target_rvt = self._get_rvt(agent, target)
            target_has_rvt = target_rvt is not None and target_rvt > 0.0

            if not target_accessible or (
                self.unavailable_target_is_hof and not target_has_rvt
            ):
                d_target[agent] = self._get_distance(agent, target)
                d_serving[agent] = self._get_distance(agent, serving)
                execution_triggered = bool(
                    serving is not None
                    and d_target[agent] is not None
                    and d_serving[agent] is not None
                    and d_target[agent]
                    < d_serving[agent] - self.distance_offset_m
                )
                self.current_preparation_ue[agent] = None
                prepared_expired[agent] = True
                if self.unavailable_target_is_hof and execution_triggered:
                    execution_type[agent] = "cho"
                    execution_result[agent] = "failure"
                    execution_failure_reason[agent] = (
                        "target_no_rvt"
                        if not target_has_rvt
                        else "target_inaccessible"
                    )
                    hof_reason[agent] = execution_failure_reason[agent]
                continue

            if serving is None:
                execution_type[agent] = "attach"
                execution_target[agent] = target
                d_target[agent] = self._get_distance(agent, target)
                continue

            if target == serving:
                continue

            d_target[agent] = self._get_distance(agent, target)
            d_serving[agent] = self._get_distance(agent, serving)

            if not self._is_sat_accessible(agent, serving):
                if self.force_reconnect_on_serving_loss:
                    execution_type[agent] = "reconnect"
                    execution_target[agent] = target
                    continue

            if d_target[agent] is None or d_serving[agent] is None:
                continue

            if d_target[agent] < d_serving[agent] - self.distance_offset_m:
                execution_type[agent] = "cho"
                execution_target[agent] = target

        # In the no-persistence ablation, a preparation is valid only for the
        # current t -> t+1 transition. Targets that did not trigger execution
        # are discarded before the next observation is built.
        if not self.persistent_preparation:
            for agent in agents:
                if agent not in execution_target:
                    self.current_preparation_ue[agent] = None

        # 4) Resolve simultaneous executions using the load and ES measured
        #    at t+1, then apply the resulting serving assignments.
        accepted, failed = self._resolve_capacity(execution_target)

        for agent, target in accepted.items():
            execution_result[agent] = "success"
            self.current_association_ue[agent] = target
            self.current_preparation_ue[agent] = None

        for agent in failed:
            execution_result[agent] = "failure"
            execution_failure_reason[agent] = "target_capacity"
            if execution_type[agent] == "cho":
                hof_reason[agent] = "target_capacity"
            self.current_preparation_ue[agent] = None

        ho_success = {
            a: execution_type[a] == "cho" and execution_result[a] == "success"
            for a in agents
        }
        hof = {
            a: execution_type[a] == "cho" and execution_result[a] == "failure"
            for a in agents
        }

        # 5) Outage is also evaluated at t+1. A HOF keeps the previous serving
        #    satellite whenever that old link is still accessible.
        outage = {a: False for a in agents}
        for agent in agents:
            serving = self.current_association_ue.get(agent)
            if serving is None or not self._is_sat_accessible(agent, serving):
                outage[agent] = True
                self.current_association_ue[agent] = None

        self._rebuild_sat_load()
        self._invalidate_observation_cache()

        # 6) Reward is calculated from the resulting state at t+1.
        #    serving_before is only the satellite identity from t; _compute_reward
        #    now reads both old- and new-serving ES from actual_df(t+1).
        self.last_reward_components = {}
        individual_rewards = {
            agent: self._compute_reward(
                agent,
                serving_before[agent],
                execution_type[agent],
                execution_result[agent],
                hof[agent],
                outage[agent],
                invalid_action[agent],
            )
            for agent in agents
        }

        global_reward = float(np.mean(list(individual_rewards.values())))
        rewards = (
            {a: global_reward for a in agents}
            if self.reward_scope == "global"
            else individual_rewards
        )

        transition_metrics = {
            a: self._get_serving_metrics(a, hof[a])
            for a in agents
        }

        # 7) observation(t+1) is built after the transition so is_serving,
        #    is_prepared_target, load_ratio and the next action mask are aligned
        #    with the state that produced reward(t+1).
        self._generate_action_mask()
        observations = self._get_all_observations()

        # There is no action at the final timestamp because no t+1 exists.
        done = self.actual_time_idx >= len(self.timestamps) - 1
        terminations = {a: done for a in agents}
        truncations = {a: False for a in agents}

        next_masks = {
            a: (
                np.zeros(self.n_candidates_per_ue, dtype=np.int8)
                if done
                else self.actual_dict_masks[a].copy()
            )
            for a in agents
        }

        infos = {}
        for agent in agents:
            infos[agent] = {
                # Explicitly separate when the decision was made from when its
                # consequence/reward was evaluated.
                "decision_timestamp": decision_time,
                "decision_time_idx": decision_idx,
                "decision_time": decision_time,
                "transition_time": result_time,
                "transition_time_idx": result_idx,
                "next_decision_time": None if done else result_time,
                "next_time_idx": None if done else result_idx,
                "timestamp": result_time,
                "time_idx": result_idx,
                "reward_timestamp": result_time,
                "observation_timestamp": result_time,
                "action": action_used[agent],
                "quantized_action": action_used[agent],
                "raw_action": raw_action_used[agent],
                "action_mode": (
                    "continuous_quantized"
                    if self.use_continuous_actions
                    else "discrete"
                ),
                "action_space_type": self.action_space_type,
                "action_mask": next_masks[agent],
                **self.action_mask_diagnostics.get(agent, {}),
                "selected_target": selected_target[agent],
                "serving_before": serving_before[agent],
                "serving_after": self.current_association_ue.get(agent),
                "prepared_before": prepared_before[agent],
                "prepared_target": self.current_preparation_ue.get(agent),
                "preparation_changed": preparation_changed[agent],
                "preparation_cancelled": preparation_cancelled[agent],
                "prepared_expired": prepared_expired[agent],
                "prepared_target_expired": prepared_expired[agent],
                "execution_type": execution_type[agent],
                "execution_result": execution_result[agent],
                "execution_failure_reason": execution_failure_reason[agent],
                "desired_handover": execution_type[agent] != "none",
                "accepted": execution_result[agent] == "success",
                "cho_execution_attempt": execution_type[agent] == "cho",
                "cho_success": ho_success[agent],
                "cho_failure": hof[agent],
                "attach_attempt": execution_type[agent] == "attach",
                "attach_success": (
                    execution_type[agent] == "attach"
                    and execution_result[agent] == "success"
                ),
                "attach_failure": (
                    execution_type[agent] == "attach"
                    and execution_result[agent] == "failure"
                ),
                "forced_reconnect_attempt": execution_type[agent] == "reconnect",
                "forced_reconnect_success": (
                    execution_type[agent] == "reconnect"
                    and execution_result[agent] == "success"
                ),
                "forced_reconnect_failure": (
                    execution_type[agent] == "reconnect"
                    and execution_result[agent] == "failure"
                ),
                "d_target_m": d_target[agent],
                "d_serving_m": d_serving[agent],
                "ho_success": ho_success[agent],
                "hof": hof[agent],
                "hof_reason": hof_reason[agent],
                "hof_target_capacity": hof_reason[agent] == "target_capacity",
                "hof_target_no_rvt": hof_reason[agent] == "target_no_rvt",
                "hof_target_inaccessible": (
                    hof_reason[agent] == "target_inaccessible"
                ),
                "outage": outage[agent],
                "invalid_action": invalid_action[agent],
                "no_candidate": no_candidate[agent],
                "reward_individual": individual_rewards[agent],
                "reward_returned": rewards[agent],
                "reward_components": self.last_reward_components.get(agent, {}),
                "sat_load": dict(self.sat_load),
                "serving_sat": self.current_association_ue.get(agent),
                **transition_metrics[agent],
            }

        if done:
            self.agents = []

        return observations, rewards, terminations, truncations, infos

    # ------------------------------------------------------------------
    # Timestamp data and candidate ranking
    # ------------------------------------------------------------------

    def _update_current_data(self):
        # actual_df keeps every link because the serving satellite can leave Top-K.
        actual_indices = self._timestamp_indices.get(self.actual_timestamp, ())
        self.actual_df = self.df.iloc[actual_indices].copy()
        candidate_indices = self._candidate_timestamp_indices.get(
            self.actual_timestamp, ()
        )
        self.candidate_df = self._ranked_candidates.iloc[candidate_indices].copy()

        link_records = self.actual_df.to_dict("records")
        self._link_rows = {
            (str(row["ue_name"]), str(row["gnb_name"])): row
            for row in link_records
        }
        candidate_records = self.candidate_df.sort_values(
            ["ue_name", "candidate_rank"]
        ).to_dict("records")
        self._candidate_rows_by_ue = {}
        self._candidate_rows_by_rank = {}
        for row in candidate_records:
            ue = str(row["ue_name"])
            rank = int(row["candidate_rank"])
            self._candidate_rows_by_ue.setdefault(ue, []).append(row)
            self._candidate_rows_by_rank[(ue, rank)] = row
        self._invalidate_observation_cache()

    def _precompute_ranked_candidates(self):
        """Rank the static link measurements once for all episodes."""
        # Equation (26) defines candidates as accessible satellites only.
        ranked = self.df.loc[self.df["is_accessible"].astype(int) == 1].copy()
        common = [self.time_col, "ue_name"]

        if self.ranked_type == "distance":
            columns = common + ["is_accessible", "distance_m", "gnb_name"]
            ascending = [True, True, False, True, True]
        elif self.ranked_type == "max_es":
            columns = common + ["is_accessible", "esbps", "gnb_name"]
            ascending = [True, True, False, False, True]
        elif self.ranked_type == "max_rvt":
            columns = common + ["is_accessible", "rvt_s", "gnb_name"]
            ascending = [True, True, False, False, True]
        elif self.ranked_type == "gnb_name":
            columns = common + ["is_accessible", "gnb_name"]
            ascending = [True, True, False, True]
        else:
            # Less common experimental rankings retain the reference logic.
            frames = []
            for timestamp in self.timestamps:
                indices = self._timestamp_indices.get(timestamp, ())
                self.actual_df = self.df.iloc[indices].copy()
                frames.append(self.generate_rank_by_timestamp())
            return pd.concat(frames, ignore_index=True)

        ranked = ranked.sort_values(columns, ascending=ascending)
        ranked = ranked.groupby(common, sort=False).head(
            self.n_candidates_per_ue
        ).copy()
        ranked["candidate_rank"] = ranked.groupby(
            common, sort=False
        ).cumcount().astype(int)
        return ranked.reset_index(drop=True)

    def generate_rank_by_timestamp(self):
        ranked = []

        for _, group in self.actual_df.groupby("ue_name", sort=False):
            group = group.loc[group["is_accessible"].astype(int) == 1].copy()

            if self.ranked_type == "distance":
                group = group.sort_values(
                    ["is_accessible", "distance_m", "gnb_name"],
                    ascending=[False, True, True],
                )
            elif self.ranked_type == "max_es":
                group = group.sort_values(
                    ["is_accessible", "esbps", "gnb_name"],
                    ascending=[False, False, True],
                )
            elif self.ranked_type == "max_rvt":
                group = group.sort_values(
                    ["is_accessible", "rvt_s", "gnb_name"],
                    ascending=[False, False, True],
                )
            elif self.ranked_type == "gnb_name":
                group = group.sort_values(
                    ["is_accessible", "gnb_name"],
                    ascending=[False, True],
                )
            elif self.ranked_type == "paper_like":
                d = group["distance_m"].astype(float)
                rvt = group["rvt_s"].astype(float)
                es = group["esbps"].astype(float)
                d = (d - d.min()) / (d.max() - d.min() + 1e-9)
                rvt = (rvt - rvt.min()) / (rvt.max() - rvt.min() + 1e-9)
                es = (es - es.min()) / (es.max() - es.min() + 1e-9)
                group["candidate_score"] = (
                    es + 0.5 * rvt - 0.5 * d + 10.0 * group["is_accessible"]
                )
                group = group.sort_values(
                    ["candidate_score", "gnb_name"], ascending=[False, True]
                )
            else:
                raise ValueError(f"Unknown ranked_type={self.ranked_type!r}")

            group = group.head(self.n_candidates_per_ue).copy()
            group["candidate_rank"] = np.arange(len(group), dtype=int)
            ranked.append(group)

        if not ranked:
            return self.actual_df.iloc[0:0].copy()
        return pd.concat(ranked, ignore_index=True)

    # ------------------------------------------------------------------
    # Action parsing helpers
    # ------------------------------------------------------------------

    def _parse_action(self, raw_action):

        if self.action_space_type == "discrete":
            return self._parse_discrete_action(raw_action)

        return self._parse_continuous_action(raw_action)


    def _parse_discrete_action(self, raw_action):

        arr = np.asarray(raw_action).reshape(-1)

        if arr.size == 0:
            return 0

        try:
            return int(arr[0])

        except (TypeError, ValueError, OverflowError):
            return -1

    def _parse_continuous_action(self, raw_action):

        arr = np.asarray(
            raw_action,
            dtype=np.float32
        ).reshape(-1)

        if arr.size == 0:
            value = -1.0
        else:
            value = float(arr[0])

        if not np.isfinite(value):
            value = -1.0

        value = np.clip(
            value,
            -1.0,
            1.0
        )

        scaled = (
            (value + 1.0)
            / 2.0
            * self.n_candidates_per_ue
        )

        action = int(np.floor(scaled))

        return int(
            np.clip(
                action,
                0,
                self.n_candidates_per_ue - 1
            )
        )

    # ------------------------------------------------------------------
    # Candidate and link helpers
    # ------------------------------------------------------------------

    def _get_candidate(self, ue_name, action):
        if action < 0 or action >= self.n_candidates_per_ue:
            return None

        return self._candidate_rows_by_rank.get((str(ue_name), int(action)))

    def _get_link_row(self, ue_name, sat_name):
        if sat_name is None:
            return None

        return self._link_rows.get((str(ue_name), str(sat_name)))

    def _is_sat_accessible(self, ue_name, sat_name):
        row = self._get_link_row(ue_name, sat_name)
        return row is not None and bool(int(row.get("is_accessible", 0)))

    def _get_distance(self, ue_name, sat_name):
        row = self._get_link_row(ue_name, sat_name)
        if row is None:
            return None
        value = float(row.get("distance_m", np.nan))
        return value if np.isfinite(value) else None

    def _get_es(self, ue_name, sat_name):
        row = self._get_link_row(ue_name, sat_name)
        if row is None:
            return 0.0
        value = float(row.get("esbps", 0.0))
        if not np.isfinite(value):
            return 0.0
        return max(value, 0.0)

    def _get_rvt(self, ue_name, sat_name):
        row = self._get_link_row(ue_name, sat_name)
        if row is None:
            return None
        value = float(row.get("rvt_s", np.nan))
        return value if np.isfinite(value) else None

    def _candidate_is_selectable(self, ue_name, candidate):
        if int(candidate.get("is_accessible", 0)) != 1:
            return False
        if not self.using_lb_at_mask:
            return True
        sat_name = str(candidate["gnb_name"])
        # The preventive threshold applies only to new arrivals. Remaining on
        # the current serving satellite does not consume another channel.
        if self.current_association_ue.get(ue_name) == sat_name:
            return True
        return self._projected_load(ue_name, sat_name) <= self.max_allowed_load

    def _is_sat_selectable(self, ue_name, sat_name):
        """Validate a prepared target at execution time.

        The preventive threshold was enforced when the action was selected.
        Here only accessibility is checked; simultaneous requests are resolved
        against physical capacity by ``_resolve_capacity``.
        """
        return self._is_sat_accessible(ue_name, sat_name)

    def _has_selectable_candidate(self, ue_name):
        rows = self._candidate_rows_by_ue.get(str(ue_name), ())
        return any(
            self._candidate_is_selectable(ue_name, row)
            for row in rows
        )

    # ------------------------------------------------------------------
    # Load and capacity
    # ------------------------------------------------------------------

    @property
    def max_allowed_load(self):
        """Preventive load limit used only to build the action mask."""
        return min(
            self.max_channels_per_sat,
            int(np.floor(
                self.max_channels_per_sat * self.load_balance_threshold + 1e-12
            )),
        )

    def _projected_load(self, ue_name, sat_name):
        load = int(self.sat_load[str(sat_name)])
        return load if self.current_association_ue.get(ue_name) == sat_name else load + 1

    def _rebuild_sat_load(self):
        self.sat_load = Counter(
            sat for sat in self.current_association_ue.values() if sat is not None
        )

    def _initialize_serving(self):
        self.current_association_ue = {a: None for a in self.possible_agents}
        self.current_preparation_ue = {a: None for a in self.possible_agents}
        self.sat_load = Counter()

        order = list(self.possible_agents)
        self.np_random.shuffle(order)

        for ue_name in order:
            candidates = sorted(
                (
                    row
                    for row in self._candidate_rows_by_ue.get(str(ue_name), ())
                    if int(row["is_accessible"]) == 1
                ),
                key=lambda row: float(row["esbps"]),
                reverse=True,
            )

            for row in candidates:
                sat = str(row["gnb_name"])
                # Initial attachment uses the full physical capacity. The
                # lower load-balance threshold is only a preventive mask rule.
                if self.sat_load[sat] + 1 <= self.max_channels_per_sat:
                    self.current_association_ue[ue_name] = sat
                    self.sat_load[sat] += 1
                    break

    def _resolve_capacity(self, execution_target):
        if not execution_target:
            return {}, set()

        base_load = Counter(
            sat for sat in self.current_association_ue.values() if sat is not None
        )
        accepted_agents = set(execution_target)
        failed = set()

        while True:
            final_load = Counter(base_load)
            for agent in accepted_agents:
                old = self.current_association_ue.get(agent)
                target = execution_target[agent]
                if old is not None:
                    final_load[old] -= 1
                final_load[target] += 1

            overloaded = [
                sat for sat, load in final_load.items()
                # Individually valid simultaneous decisions may cross the
                # preventive threshold; reject only above physical capacity.
                if load > self.max_channels_per_sat
                and any(execution_target[a] == sat for a in accepted_agents)
            ]
            if not overloaded:
                break

            changed = False
            for sat in sorted(overloaded):
                excess = final_load[sat] - self.max_channels_per_sat
                incoming = [
                    a for a in accepted_agents if execution_target[a] == sat
                ]
                incoming.sort(key=lambda a: (self._get_es(a, sat), str(a)))

                for agent in incoming[:excess]:
                    accepted_agents.remove(agent)
                    failed.add(agent)
                    changed = True

            if not changed:
                raise RuntimeError("Capacity arbitration did not converge")

        return {a: execution_target[a] for a in accepted_agents}, failed

    # ------------------------------------------------------------------
    # Action mask and observation
    # ------------------------------------------------------------------

    def _generate_action_mask(self):
        self.actual_dict_masks = {}
        self.action_mask_diagnostics = {}

        if not self.use_action_mask:
            available = np.ones(self.n_candidates_per_ue, dtype=np.int8)
            self.actual_dict_masks = {
                ue_name: available.copy() for ue_name in self.possible_agents
            }
            self.action_mask_diagnostics = {
                ue_name: {
                    "action_mask_valid_count": self.n_candidates_per_ue,
                    "action_mask_emitted_count": self.n_candidates_per_ue,
                    "action_mask_accessible_count": self.n_candidates_per_ue,
                    "action_mask_load_blocked_count": 0,
                    "action_mask_load_blocked_fraction": 0.0,
                    "action_mask_valid_fraction": 1.0,
                    "action_mask_fallback": False,
                    "load_balance_mask_enabled": False,
                    "load_balance_threshold": self.load_balance_threshold,
                    "max_allowed_load": self.max_allowed_load,
                    "physical_capacity": self.max_channels_per_sat,
                }
                for ue_name in self.possible_agents
            }
            return

        for ue_name in self.possible_agents:
            mask = np.zeros(self.n_candidates_per_ue, dtype=np.int8)
            rows = self._candidate_rows_by_ue.get(str(ue_name), ())
            accessible_count = 0
            load_blocked_count = 0

            for row in rows:
                rank = int(row["candidate_rank"])
                if rank < 0 or rank >= self.n_candidates_per_ue:
                    continue
                accessible = int(row.get("is_accessible", 0)) == 1
                accessible_count += int(accessible)
                blocked_by_load = bool(
                    accessible
                    and self.using_lb_at_mask
                    and self.current_association_ue.get(ue_name)
                    != str(row["gnb_name"])
                    and self._projected_load(ue_name, str(row["gnb_name"]))
                    > self.max_allowed_load
                )
                load_blocked_count += int(blocked_by_load)
                mask[rank] = int(accessible and not blocked_by_load)

            # Safe fallback for algorithms that do not accept an all-zero mask.
            actual_valid_count = int(mask.sum())
            fallback = actual_valid_count == 0
            if fallback:
                mask[0] = 1

            self.actual_dict_masks[ue_name] = mask
            self.action_mask_diagnostics[ue_name] = {
                "action_mask_valid_count": actual_valid_count,
                "action_mask_emitted_count": int(mask.sum()),
                "action_mask_accessible_count": accessible_count,
                "action_mask_load_blocked_count": load_blocked_count,
                "action_mask_load_blocked_fraction": (
                    load_blocked_count / max(accessible_count, 1)
                ),
                "action_mask_valid_fraction": (
                    actual_valid_count / self.n_candidates_per_ue
                ),
                "action_mask_fallback": fallback,
                "load_balance_mask_enabled": self.using_lb_at_mask,
                "load_balance_threshold": self.load_balance_threshold,
                "max_allowed_load": self.max_allowed_load,
                "physical_capacity": self.max_channels_per_sat,
            }

    def get_avail_actions(self):
        if not self.agents:
            return np.ones(
                (len(self.possible_agents), self.n_candidates_per_ue), dtype=np.int8
            )
        return np.stack(
            [self.actual_dict_masks[a] for a in self.possible_agents]
        ).astype(np.int8)

    def _set_spaces(self):
        obs_shape = (
            (self.n_candidates_per_ue * self.n_features,)
            if self.using_flatten_obs
            else (self.n_candidates_per_ue, self.n_features)
        )

        self.observation_spaces = {
            agent: spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=obs_shape,
                dtype=np.float32,
            )
            for agent in self.possible_agents
        }

        if self.action_space_type == "discrete":

            self.action_spaces = {
                agent: spaces.Discrete(
                    self.n_candidates_per_ue
                )
                for agent in self.possible_agents
            }

        elif self.action_space_type == "continuous":

            self.action_spaces = {
                agent: spaces.Box(
                    low=-1.0,
                    high=1.0,
                    shape=(1,),
                    dtype=np.float32,
                )
                for agent in self.possible_agents
            }

        else:
            raise ValueError(
                f"Unknown action_space_type="
                f"{self.action_space_type!r}"
            )

    def _get_all_observations(self):
        if self._observation_cache is None:
            self._observation_cache = {
                a: self._get_observation(a) for a in self.agents
            }
        return self._observation_cache

    def _invalidate_observation_cache(self):
        self._observation_cache = None
        self._global_state_cache = None

    def _get_observation(self, ue_name):
        rows = self._candidate_rows_by_ue.get(str(ue_name), ())

        obs = np.zeros(
            (self.n_candidates_per_ue, self.n_features), dtype=np.float32
        )
        serving = self.current_association_ue.get(ue_name)
        prepared = self.current_preparation_ue.get(ue_name)

        for row in rows:
            rank = int(row["candidate_rank"])
            sat = str(row["gnb_name"])
            values = {
                "esbps": float(row.get("esbps", 0.0)),
                "distance_m": float(row.get("distance_m", 0.0)),
                "delta_distance_m": float(row.get("delta_distance_m", 0.0)),
                "rvt_s": float(row.get("rvt_s", 0.0)),
                "elevation_deg": float(row.get("elevation_deg", 0.0)),
                "channels_used": float(self.sat_load[sat]),
                "load_ratio": self.sat_load[sat] / self.max_channels_per_sat,
                "candidate_rank": float(rank)
                / max(self.n_candidates_per_ue - 1, 1),
                "is_serving": float(serving == sat),
                "is_prepared_target": float(prepared == sat),
                "is_accessible": float(int(row.get("is_accessible", 0)) == 1),
            }

            for j, col in enumerate(self.evaluated_features):
                value = values[col]
                obs[rank, j] = (
                    self._normalize(col, value)
                    if col in self.norm_stats
                    else value
                )

        return obs.reshape(-1) if self.using_flatten_obs else obs

    # ------------------------------------------------------------------
    # Reward configuration and calculation
    # ------------------------------------------------------------------

    def _setup_reward(self):

        if self.reward_scheme == "ilcho":
            self._setup_ilcho_reward()

        elif self.reward_scheme == "proposed":
            self._setup_proposed_reward()

        else:
            raise ValueError(
                f"Unknown reward scheme: {self.reward_scheme}"
            )

    def _setup_ilcho_reward(self):

        params = self.reward_params

        self.hof_penalty = float(
            params.get("hof_penalty", -2.0)
        )

        self.ho_penalty = float(
            params.get("ho_penalty", -0.2)
        )

        self.es_weight = float(
            params.get("es_weight", 1.0)
        )

        self.rvt_weight = float(
            params.get("rvt_weight", 0.3)
        )

        self.es_sigmoid_center = params.get("es_sigmoid_center")
        if self.es_sigmoid_center is None:
            self.es_sigmoid_center = float(self.df["esbps"].median())

        self.es_sigmoid_scale = float(
            params.get("es_sigmoid_scale", 1.0)
        )

        self.rvt_sigmoid_center = params.get("rvt_sigmoid_center")
        if self.rvt_sigmoid_center is None:
            self.rvt_sigmoid_center = float(self.df["rvt_s"].median())

        self.rvt_sigmoid_scale = float(
            params.get("rvt_sigmoid_scale", 1.0)
        )

    def _setup_proposed_reward(self):

        params = self.reward_params

        self.es_reward_max = float(
            params.get("es_reward_max", 7.0)
        )
        if self.es_reward_max <= 0.0:
            raise ValueError("es_reward_max must be greater than zero")

        self.es_reward_weight = float(
            params.get("es_reward_weight", 0.5)
        )

        self.ho_gain_weight = float(
            params.get("ho_gain_weight", 0.5)
        )

        self.min_ho_gain = float(
            params.get("min_ho_gain", 0.20)
        )

        self.ho_cost = float(
            params.get("ho_cost", 0.10)
        )

        self.rescue_bonus = float(
            params.get("rescue_bonus", 0.70)
        )

        self.hof_cost = float(
            params.get("hof_cost", 0.6)
        )

        self.outage_cost = float(
            params.get("outage_cost", 0.4)
        )

        self.invalid_action_cost = float(
            params.get("invalid_action_cost", 1.5)
        )

    def _compute_reward(
        self,
        agent: str,
        serving_before: Optional[str],
        execution_type: str,
        execution_result: str,
        hof: bool,
        outage: bool,
        invalid_action: bool,
    ) -> float:

        if self.reward_scheme == "ilcho":
            return self._compute_ilcho_reward(
                agent=agent,
                hof=hof,
                execution_type=execution_type,
                execution_result=execution_result,
            )

        elif self.reward_scheme == "proposed":
            return self._compute_proposed_reward(
                agent=agent,
                serving_before=serving_before,
                execution_type=execution_type,
                execution_result=execution_result,
                hof=hof,
                outage=outage,
                invalid_action=invalid_action,
            )

        raise ValueError(
            f"Unknown reward scheme: {self.reward_scheme}"
        )

    def _compute_proposed_reward(
        self,
        agent: str,
        serving_before: Optional[str],
        execution_type: str,
        execution_result: str,
        hof: bool,
        outage: bool,
        invalid_action: bool,
    ) -> float:

        serving_after = self.current_association_ue.get(agent)

        # Ambos avaliados no timestamp t+1
        es_before = self._get_es(agent, serving_before)

        raw_es_after = self._get_es(agent, serving_after)

        # HOF -> blackout de ES durante esse timestamp
        es_after = 0.0 if hof else raw_es_after

        q_before = self._normalize_es_reward(es_before)
        q_after = self._normalize_es_reward(es_after)

        service_term = (
            self.es_reward_weight
            * q_after
        )

        # Qualidade relativa do novo serving
        delta_q = q_after - q_before

        ho_success = (
            execution_type == "cho"
            and execution_result == "success"
        )
        reconnect_success = (
            execution_type == "reconnect"
            and execution_result == "success"
        )
        mobility_success = ho_success or reconnect_success

        # Only improvements above the hysteresis-like margin are rewarded.
        # A small successful handover therefore keeps the service reward but
        # pays the fixed mobility cost without receiving a gain bonus.
        effective_gain = (
            max(0.0, delta_q - self.min_ho_gain)
            if mobility_success
            else 0.0
        )
        ho_gain_term = self.ho_gain_weight * effective_gain
        ho_cost_term = self.ho_cost * float(mobility_success)

        # Causal one-step counterfactual evaluated at t+1: a successful forced
        # reconnect rescued the UE when its previous serving link was no longer
        # accessible. No timestamp beyond the current transition is consulted.
        old_serving_inaccessible = bool(
            serving_before is not None
            and not self._is_sat_accessible(agent, serving_before)
        )
        rescue = bool(reconnect_success and old_serving_inaccessible)
        rescue_term = self.rescue_bonus * float(rescue)

        hof_cost_term = (
            self.hof_cost
            * float(hof)
        )

        outage_cost_term = (
            self.outage_cost
            * float(outage)
        )

        invalid_cost_term = (
            self.invalid_action_cost
            * float(invalid_action)
        )

        reward = (
            service_term
            + ho_gain_term
            + rescue_term
            - ho_cost_term
            - hof_cost_term
            - outage_cost_term
            - invalid_cost_term
        )

        self.last_reward_components[agent] = {
            "service": float(service_term),
            "q_before": float(q_before),
            "q_after": float(q_after),
            "delta_q": float(delta_q),
            "effective_ho_gain": float(effective_gain),
            "ho_gain": float(ho_gain_term),
            "ho_cost": float(ho_cost_term),
            "rescue": float(rescue),
            "rescue_bonus": float(rescue_term),
            "hof_cost": float(hof_cost_term),
            "outage_cost": float(outage_cost_term),
            "invalid_action_cost": float(invalid_cost_term),
            "total": float(reward),
        }

        return float(reward)

    def _normalize_es_reward(self, es: float) -> float:
        return float(
            np.clip(
                es / self.es_reward_max,
                0.0,
                1.0,
            )
        )

    def _compute_ilcho_reward(
        self,
        agent: str,
        hof: bool,
        execution_type: str,
        execution_result: str,
    ) -> float:

        ho_success = (
            execution_type == "cho"
            and execution_result == "success"
        )

        if hof:
            return self.hof_penalty

        if ho_success:
            return self.ho_penalty

        serving_sat = self.current_association_ue.get(agent)

        if serving_sat is None:
            return self.hof_penalty

        row = self._get_link_row(agent, serving_sat)

        if row is None:
            return self.hof_penalty

        es = float(row["esbps"])
        rvt = float(row["rvt_s"])

        return self._ilcho_service_reward(
            es=es,
            rvt=rvt,
        )

    def _ilcho_service_reward(
        self,
        es: float,
        rvt: float,
    ) -> float:

        es_score = self._sigmoid(
            es,
            self.es_sigmoid_center,
            self.es_sigmoid_scale,
        )

        rvt_score = self._sigmoid(
            rvt,
            self.rvt_sigmoid_center,
            self.rvt_sigmoid_scale,
        )

        return float(
            self.es_weight * es_score
            + self.rvt_weight * rvt_score
        )

    def _sigmoid(
        self,
        value: float,
        center: Optional[float],
        scale: float,
    ) -> float:

        center = 0.0 if center is None else float(center)
        z = (
            value - center
        ) / max(scale, 1e-9)

        z = np.clip(z, -60.0, 60.0)

        return float(
            1.0 / (1.0 + np.exp(-z))
        )

    def _get_serving_metrics(self, agent, hof=False):
        serving = self.current_association_ue.get(agent)
        row = self._get_link_row(agent, serving)

        if row is None:
            return {
                "serving_esbps": 0.0,
                "serving_esbps_raw": 0.0,
                "serving_rvt_s": 0.0,
                "serving_elevation_deg": 0.0,
                "serving_distance_m": None,
                "serving_load_ratio": 0.0,
            }

        raw_es = float(row.get("esbps", 0.0))
        return {
            "serving_esbps": 0.0 if self.zero_es_on_hof and hof else raw_es,
            "serving_esbps_raw": raw_es,
            "serving_rvt_s": float(row.get("rvt_s", 0.0)),
            "serving_elevation_deg": float(row.get("elevation_deg", 0.0)),
            "serving_distance_m": float(row.get("distance_m", 0.0)),
            "serving_load_ratio": self.sat_load[str(serving)] / self.max_channels_per_sat,
        }

    def _get_all_infos(self):
        infos = {}
        for agent in self.agents:
            infos[agent] = {
                "timestamp": self.actual_timestamp,
                "time_idx": self.actual_time_idx,
                "serving_sat": self.current_association_ue.get(agent),
                "prepared_target": self.current_preparation_ue.get(agent),
                "action_mask": self.actual_dict_masks[agent].copy(),
                **self.action_mask_diagnostics.get(agent, {}),
                "sat_load": dict(self.sat_load),
                **self._get_serving_metrics(agent),
            }
        return infos

    # ------------------------------------------------------------------
    # Dataset preparation / normalization
    # ------------------------------------------------------------------

    def _validate_dataframe(self):
        required = {
            self.time_col,
            "ue_name",
            "gnb_name",
            "distance_m",
            "esbps",
            "rvt_s",
            "elevation_deg",
            "is_accessible",
        }
        missing = required.difference(self.df.columns)
        if missing:
            raise ValueError(f"Missing dataframe columns: {sorted(missing)}")

    def _add_delta_distance(self):
        if "delta_distance_m" in self.df.columns:
            return
        order_col = "time_idx" if "time_idx" in self.df.columns else self.time_col
        self.df = self.df.sort_values(["ue_name", "gnb_name", order_col]).copy()
        self.df["delta_distance_m"] = (
            self.df.groupby(["ue_name", "gnb_name"])["distance_m"]
            .diff()
            .fillna(0.0)
        )

    def _build_normalization_stats(self):
        self.norm_stats: Dict[str, Tuple[float, float]] = {}
        for col in [
            "esbps",
            "distance_m",
            "delta_distance_m",
            "rvt_s",
            "elevation_deg",
        ]:
            values = pd.to_numeric(self.df[col], errors="coerce")
            mean, std = float(values.mean()), float(values.std())
            if not np.isfinite(mean):
                mean = 0.0
            if not np.isfinite(std) or std == 0.0:
                std = 1.0
            self.norm_stats[col] = (mean, std)

    def _normalize(self, col, value):
        if not self.normalize:
            return float(value)
        mean, std = self.norm_stats[col]
        return float((value - mean) / std)

    # ------------------------------------------------------------------
    # EPyMARL helpers
    # ------------------------------------------------------------------

    def get_global_state(self):
        if not self.agents:
            return np.zeros(self.state_shape, dtype=np.float32)
        if self._global_state_cache is None:
            obs = self._get_all_observations()
            self._global_state_cache = np.concatenate(
                [obs[a].reshape(-1) for a in self.possible_agents]
            ).astype(np.float32)
        return self._global_state_cache

    @property
    def obs_shape(self):
        return self.n_candidates_per_ue * self.n_features

    @property
    def n_candidates(self):
        """Backward-compatible name used by ILCHO wrappers."""
        return self.n_candidates_per_ue

    @property
    def current_t_idx(self):
        """Backward-compatible index of the observation currently exposed."""
        return self.actual_time_idx

    @property
    def current_serving(self):
        return self.current_association_ue

    @property
    def prepared_target(self):
        return self.current_preparation_ue

    @property
    def use_continuous_actions(self):
        return self.action_space_type == "continuous"

    @property
    def type_env(self):
        names = {
            "all_features": "full",
            "compact_cho": "compact_cho",
            "paper": "paper",
        }
        return names.get(self.observation_space_type, self.observation_space_type)

    @property
    def reward_mode(self):
        return {"ilcho": "sigmoid_ilcho", "proposed": "es_smooth"}.get(
            self.reward_scheme,
            self.reward_scheme,
        )

    def candidate_index_to_continuous_action(self, action_idx: int) -> np.ndarray:
        """Map a candidate index to the center of its continuous action bin."""
        idx = int(np.clip(action_idx, 0, self.n_candidates_per_ue - 1))
        width = 2.0 / max(self.n_candidates_per_ue, 1)
        value = -1.0 + (idx + 0.5) * width
        return np.asarray([np.clip(value, -1.0, 1.0)], dtype=np.float32)

    @property
    def state_shape(self):
        return len(self.possible_agents) * self.obs_shape

    def render(self):
        print(f"time_idx={self.actual_time_idx}, {self.time_col}={self.actual_timestamp}")
        print("serving:", self.current_association_ue)
        print("prepared:", self.current_preparation_ue)
        print("load:", dict(self.sat_load))

    def close(self):
        pass


if __name__ == "__main__":
    # Exemplo mínimo de execução local.
    env_cfg = {
        "n_candidates_per_ue": 15,
        "max_channels_per_sat": 8,
        "load_balance_threshold": 0.70,
        "distance_offset_m": 50_000,
        "time_col": "timestamp",
        "ranked_type": "distance",
    }

    agent_cfg = {
        "flatten_obs": True,
        "reward_scope": "global",
        "observation_space_type": "compact_cho",
        "action_space_type": "discrete",
        "normalize": True,
        "using_lb_at_mask": True,
        "zero_es_on_hof": True,
    }

    reward_cfg = {
        "reward_scheme": "proposed",

        "params": {
            "es_reward_max": 7.0,
            "es_reward_weight": 0.5,
            "ho_gain_weight": 0.5,
            "hof_cost": 0.6,
            "outage_cost": 0.4,
            "invalid_action_cost": 1.5,
        }
    }

    df = pd.read_pickle("Dataset/dataframe/resultsns3_100.pkl")
    env = choEnvironment(df, env_cfg, agent_cfg, reward_cfg)
    obs, infos = env.reset(seed=0)
    actions = {agent: 0 for agent in env.agents}
    while env.agents:
        obs, rewards, terminations, truncations, infos = env.step(actions)
        print(rewards, "\n", env.actual_timestamp, "\n\n")
