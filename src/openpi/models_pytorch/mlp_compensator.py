"""Simple MLP action compensator.

Same input/output interface as gru_compensator.py, but replaces the recurrent
GRU (and its 1D action CNN) with a plain multi-layer perceptron over the
concatenated (past_action, cur_action, past_image, cur_image) inputs.

This is an architecture baseline: it consumes exactly the same four signals as
the GRU compensator and predicts the same normalized residual, but has no
temporal/recurrent structure. Standalone PyTorch module — trained independently
of the JAX Pi0 model.
"""

import dataclasses
from typing import Optional

import torch
from torch import Tensor
from torch import nn


@dataclasses.dataclass
class MLPCompensatorConfig:
    action_dim: int = 12
    image_embedding_dim: int = 2048
    hidden_sizes: tuple = (512, 256)


class MLPCompensator(nn.Module):
    def __init__(self, config: MLPCompensatorConfig):
        super().__init__()
        self.config = config
        input_dim = 2 * config.action_dim + 2 * config.image_embedding_dim
        layers: list[nn.Module] = []
        prev = input_dim
        for h in config.hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, config.action_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        cur_action: Tensor,
        cur_image_embedding: Tensor,
        past_action: Tensor,
        past_image_embedding: Tensor,
    ) -> Tensor:
        """All inputs are (batch, D). Returns the normalized (batch, action_dim) residual."""
        x = torch.cat(
            [cur_action, past_action, cur_image_embedding, past_image_embedding],
            dim=-1,
        )
        return self.mlp(x)


def save(path: str, model: MLPCompensator) -> None:
    torch.save({"model_state_dict": model.state_dict(), "config": dataclasses.asdict(model.config)}, path)


def load(path: str, map_location: Optional[str] = None) -> MLPCompensator:
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    config = MLPCompensatorConfig(**checkpoint["config"])
    model = MLPCompensator(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model
