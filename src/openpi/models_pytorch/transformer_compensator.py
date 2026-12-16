"""Transformer action compensator.

Same input/output interface as gru_compensator.py, but uses a small
Transformer encoder instead of GRU. Total parameter count is similar
to the GRU version (~4M).

Inputs: cur_action, cur_image_embedding, past_action, past_image_embedding
Output: normalized residual correction (batch, action_dim)

The two action vectors (past, current) are preprocessed by the same 1D CNN
as in the GRU version. The CNN output is added to each image embedding to
form a 2-token sequence, which is processed by a 2-layer Transformer
encoder. The last token's output is projected to action_dim by the head.
"""

import dataclasses
from typing import Optional

import torch
from torch import Tensor
from torch import nn


@dataclasses.dataclass
class CompensatorConfig:
    action_dim: int = 12  # arm-only, matches actions/new_actions dimensionality
    image_embedding_dim: int = 2048  # PaliGemma pali_width
    cnn_out_channels: int = 64
    # Transformer config (tuned to ~4M total params, similar to GRU)
    d_model: int = 384
    nhead: int = 4
    num_layers: int = 2
    dim_feedforward: int = 768


class ActionTemporalCNN(nn.Module):
    """Same 1D CNN as gru_compensator.ActionTemporalCNN."""

    def __init__(self, config: CompensatorConfig):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels=config.action_dim,
            out_channels=config.cnn_out_channels,
            kernel_size=2,
        )
        self.act = nn.ReLU()
        self.inflate = nn.Linear(config.cnn_out_channels, config.d_model)

    def forward(self, past_action: Tensor, cur_action: Tensor) -> Tensor:
        seq = torch.stack([past_action, cur_action], dim=-1)  # (B, action_dim, 2)
        feat = self.act(self.conv(seq))  # (B, cnn_out_channels, 1)
        feat = feat.flatten(1)  # (B, cnn_out_channels)
        return self.inflate(feat)  # (B, d_model)


class TransformerCompensator(nn.Module):
    def __init__(self, config: CompensatorConfig):
        super().__init__()
        self.config = config
        self.action_cnn = ActionTemporalCNN(config)

        # Project image embeddings from pali_width to d_model
        self.img_proj = nn.Linear(config.image_embedding_dim, config.d_model)

        # Learnable positional encoding for 2 tokens
        self.pos_embedding = nn.Parameter(torch.randn(1, 2, config.d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=config.num_layers)

        self.head = nn.Linear(config.d_model, config.action_dim)

    def forward(
        self,
        cur_action: Tensor,
        cur_image_embedding: Tensor,
        past_action: Tensor,
        past_image_embedding: Tensor,
    ) -> Tensor:
        """All inputs are (batch, D). Returns the normalized (batch, action_dim) residual."""
        action_feat = self.action_cnn(past_action, cur_action)  # (B, d_model)

        past_img = self.img_proj(past_image_embedding)  # (B, d_model)
        cur_img = self.img_proj(cur_image_embedding)    # (B, d_model)

        # Fuse action temporal feature with each image embedding
        past_token = past_img + action_feat  # (B, d_model)
        cur_token = cur_img + action_feat    # (B, d_model)

        seq = torch.stack([past_token, cur_token], dim=1)  # (B, 2, d_model)
        seq = seq + self.pos_embedding

        out = self.transformer(seq)  # (B, 2, d_model)
        return self.head(out[:, -1])  # (B, action_dim) — use last token


def save(path: str, model: TransformerCompensator) -> None:
    torch.save({"model_state_dict": model.state_dict(), "config": dataclasses.asdict(model.config)}, path)


def load(path: str, map_location: Optional[str] = None) -> TransformerCompensator:
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    config = CompensatorConfig(**checkpoint["config"])
    model = TransformerCompensator(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model
