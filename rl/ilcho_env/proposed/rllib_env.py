"""Public RLlib environment entry point for the proposed formulation."""

from ..rllib_env import RLLibILCHOMultiAgentEnv

ProposedRLLibEnv = RLLibILCHOMultiAgentEnv

__all__ = ["ProposedRLLibEnv", "RLLibILCHOMultiAgentEnv"]
