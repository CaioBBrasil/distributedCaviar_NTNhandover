"""RLlib adapters for the proposed and paper-replication environments."""
from __future__ import annotations

from typing import Any, Dict, Optional

import gymnasium as gym
import numpy as np
from ray.rllib.env.multi_agent_env import MultiAgentEnv

from .proposed.config import get_case_profile, make_core_env


class RLLibILCHOMultiAgentEnv(MultiAgentEnv):
    """Wrap the PettingZoo core without relying on an additional PZ adapter."""

    def __init__(self, env_config: Optional[Dict[str, Any]] = None):
        super().__init__()
        config = dict(env_config or {})
        self.profile = get_case_profile(config.get("case", "proposed"))
        self.core = make_core_env(config)
        self.possible_agents = list(self.core.possible_agents)
        self.agents = list(self.possible_agents)
        self._agent_ids = set(self.possible_agents)

        plain_spaces = {
            agent: self.core.observation_space(agent)
            for agent in self.possible_agents
        }
        self.action_spaces = {
            agent: self.core.action_space(agent)
            for agent in self.possible_agents
        }

        if self.profile.use_action_mask and getattr(self.core, "use_continuous_actions", False):
            raise ValueError("Action mask is only supported for discrete action spaces.")

        if self.profile.use_action_mask:
            self.observation_spaces = {
                agent: gym.spaces.Dict(
                    {
                        "observations": plain_spaces[agent],
                        "action_mask": gym.spaces.Box(
                            low=0,
                            high=1,
                            shape=(self.core.n_candidates,),
                            dtype=np.float32,
                        ),
                    }
                )
                for agent in self.possible_agents
            }
        else:
            self.observation_spaces = plain_spaces

        self.observation_space = gym.spaces.Dict(self.observation_spaces)
        self.action_space = gym.spaces.Dict(self.action_spaces)
        self._obs_space_in_preferred_format = True
        self._action_space_in_preferred_format = True

    def get_observation_space(self, agent_id):
        return self.observation_spaces[agent_id]

    def get_action_space(self, agent_id):
        return self.action_spaces[agent_id]

    def _wrap_observations(self, observations, infos):
        if not self.profile.use_action_mask:
            return observations
        wrapped = {}
        for agent, obs in observations.items():
            mask = infos.get(agent, {}).get("action_mask")
            if mask is None:
                mask = np.ones(self.core.n_candidates, dtype=np.float32)
            wrapped[agent] = {
                "observations": np.asarray(obs, dtype=np.float32),
                "action_mask": np.asarray(mask, dtype=np.float32),
            }
        return wrapped

    def _format_actions_for_core(self, action_dict):
        if getattr(self.core, "use_continuous_actions", False):
            return {
                agent: np.asarray(action, dtype=np.float32).reshape(-1)
                for agent, action in action_dict.items()
            }
        return {agent: int(np.asarray(action).reshape(-1)[0]) for agent, action in action_dict.items()}

    def reset(self, *, seed=None, options=None):
        observations, infos = self.core.reset(seed=seed, options=options)
        self.agents = list(self.core.agents)
        return self._wrap_observations(observations, infos), infos

    def step(self, action_dict):
        observations, rewards, terminations, truncations, infos = self.core.step(
            self._format_actions_for_core(action_dict)
        )
        self.agents = list(self.core.agents)

        terminated_all = bool(terminations) and all(terminations.values())
        truncated_all = bool(truncations) and all(truncations.values())
        terminations = dict(terminations)
        truncations = dict(truncations)
        terminations["__all__"] = terminated_all
        truncations["__all__"] = truncated_all

        return (
            self._wrap_observations(observations, infos),
            rewards,
            terminations,
            truncations,
            infos,
        )

    def close(self):
        self.core.close()


class PaperRLLibMultiAgentEnv(RLLibILCHOMultiAgentEnv):
    """Expose the paper-replication core through RLlib's multi-agent API."""

    def __init__(self, env_config: Optional[Dict[str, Any]] = None):
        MultiAgentEnv.__init__(self)
        from .paper.config import get_case_profile as get_paper_profile
        from .paper.config import make_core_env as make_paper_core_env

        config = dict(env_config or {})
        config["case"] = "paper"
        self.profile = get_paper_profile("paper")
        self.core = make_paper_core_env(config)
        self.possible_agents = list(self.core.possible_agents)
        self.agents = list(self.possible_agents)
        self._agent_ids = set(self.possible_agents)

        plain_spaces = {
            agent: self.core.observation_space(agent)
            for agent in self.possible_agents
        }
        self.action_spaces = {
            agent: self.core.action_space(agent)
            for agent in self.possible_agents
        }
        self.observation_spaces = {
            agent: gym.spaces.Dict(
                {
                    "observations": plain_spaces[agent],
                    "action_mask": gym.spaces.Box(
                        low=0,
                        high=1,
                        shape=(self.core.n_candidates,),
                        dtype=np.float32,
                    ),
                }
            )
            for agent in self.possible_agents
        }
        self.observation_space = gym.spaces.Dict(self.observation_spaces)
        self.action_space = gym.spaces.Dict(self.action_spaces)
        self._obs_space_in_preferred_format = True
        self._action_space_in_preferred_format = True
