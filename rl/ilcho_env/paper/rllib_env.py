"""RLlib multi-agent entry point for the paper-replication environment."""

from ..rllib_env import PaperRLLibMultiAgentEnv

PaperRLLibEnv = PaperRLLibMultiAgentEnv

__all__ = ["PaperRLLibEnv", "PaperRLLibMultiAgentEnv"]
