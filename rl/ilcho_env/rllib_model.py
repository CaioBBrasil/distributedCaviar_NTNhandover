"""Old-API RLlib Torch model that masks unavailable discrete actions."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
from torch import nn

from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from ray.rllib.utils.torch_utils import FLOAT_MIN


class TorchMaskedMLP(TorchModelV2, nn.Module):
    """Shared actor/value network for observations with an ``action_mask``."""

    def __init__(
        self,
        obs_space,
        action_space,
        num_outputs: int,
        model_config: Dict,
        name: str,
    ) -> None:
        TorchModelV2.__init__(
            self, obs_space, action_space, num_outputs, model_config, name
        )
        nn.Module.__init__(self)

        original = getattr(obs_space, "original_space", obs_space)
        feature_space = original["observations"]
        input_size = int(np.prod(feature_space.shape))
        hidden = list(model_config.get("fcnet_hiddens", [256, 256]))

        def mlp(output_size: int) -> nn.Sequential:
            layers: List[nn.Module] = []
            last = input_size
            for width in hidden:
                layers.extend([nn.Linear(last, int(width)), nn.Tanh()])
                last = int(width)
            layers.append(nn.Linear(last, output_size))
            return nn.Sequential(*layers)

        self.policy_net = mlp(num_outputs)
        self.value_net = mlp(1)
        self._value_out = None

    def forward(self, input_dict, state, seq_lens):
        del seq_lens
        obs = input_dict["obs"]
        features = obs["observations"].float().reshape(obs["observations"].shape[0], -1)
        action_mask = obs["action_mask"].float()

        logits = self.policy_net(features)
        # log(0) is -inf; clamping avoids NaNs in downstream tensor operations.
        inf_mask = torch.clamp(torch.log(action_mask), min=FLOAT_MIN)
        self._value_out = self.value_net(features).squeeze(-1)
        return logits + inf_mask, state

    def value_function(self):
        if self._value_out is None:
            raise RuntimeError("forward() must be called before value_function()")
        return self._value_out