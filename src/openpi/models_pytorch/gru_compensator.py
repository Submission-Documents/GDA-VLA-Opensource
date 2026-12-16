"""GRU action compensator.

Predicts a normalized residual correction that gets added to the VLA (pi0)
policy's raw output actions: final_action = vla_action + compensator_action.

Inputs are the latest frozen cam_high embedding from the VLA and its
predicted actions at the current step and 30 steps earlier (one second at
30 Hz). The VLA provides one embedding per recorded frame during offline
precomputation and one per action chunk during deployment.

The two action vectors (past, current) are preprocessed together by a small
1D CNN to extract their temporal relationship, then "inflated" (projected up)
to the image embedding's width so the two modalities can be fused before the
GRU. Standalone PyTorch module — trained independently of the JAX Pi0 model.

Input-modality ablation: the config switches ``use_image`` / ``use_action``
remove exactly one modality while keeping the GRU, the XY gate, the regression
target, and every hyperparameter otherwise identical:

  * use_image=False  -> "no-image" ablation (action-only controller).
  * use_action=False -> "image-only" ablation (vision-only controller).
"""

import dataclasses
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor
from torch import nn


@dataclasses.dataclass
class CompensatorConfig:
    action_dim: int = 12  # arm-only, matches actions/new_actions dimensionality
    image_embedding_dim: int = 2048  # PaliGemma pali_width
    cnn_out_channels: int = 64
    gru_hidden_size: int = 512
    gru_num_layers: int = 1
    # Input-modality ablation switches (both True = the full, fused model):
    use_image: bool = True   # False -> no-image (action-only) ablation
    use_action: bool = True  # False -> image-only (vision-only) ablation


class ActionTemporalCNN(nn.Module):
    """Preprocesses (past_action, cur_action) with a 1D CNN to extract their
    temporal relationship, then inflates the result to image_embedding_dim."""

    def __init__(self, config: CompensatorConfig):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels=config.action_dim,
            out_channels=config.cnn_out_channels,
            kernel_size=2,
        )
        self.act = nn.ReLU()
        self.inflate = nn.Linear(config.cnn_out_channels, config.image_embedding_dim)

    def forward(self, past_action: Tensor, cur_action: Tensor) -> Tensor:
        # (batch, action_dim, 2) — channels=action_dim, length=2 (past, current)
        seq = torch.stack([past_action, cur_action], dim=-1)
        feat = self.act(self.conv(seq))  # (batch, cnn_out_channels, 1)
        feat = feat.flatten(1)  # (batch, cnn_out_channels)
        return self.inflate(feat)  # (batch, image_embedding_dim)


class GRUCompensator(nn.Module):
    def __init__(self, config: CompensatorConfig):
        super().__init__()
        if not config.use_image and not config.use_action:
            raise ValueError(
                "At least one input modality (use_image or use_action) must be enabled."
            )
        self.config = config
        # The action CNN is only needed when the action modality is enabled.
        self.action_cnn = ActionTemporalCNN(config) if config.use_action else None
        self.gru = nn.GRU(
            input_size=config.image_embedding_dim,
            hidden_size=config.gru_hidden_size,
            num_layers=config.gru_num_layers,
            batch_first=True,
        )
        self.head = nn.Linear(config.gru_hidden_size, config.action_dim)

    def _build_steps(
        self,
        cur_action: Tensor,
        cur_image_embedding: Tensor,
        past_action: Tensor,
        past_image_embedding: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Build the two GRU input steps from the enabled input modalities.

        Full model:  [I_past + feat, I_cur + feat], feat = ActionTemporalCNN(past, cur)
        No-image:    [feat, feat]  (image embeddings are never read)
        Image-only:  [I_past, I_cur]  (action CNN is not instantiated)
        """
        if self.action_cnn is not None:
            action_temporal_feat = self.action_cnn(past_action, cur_action)
        else:
            action_temporal_feat = None

        if self.config.use_image:
            if action_temporal_feat is None:
                return past_image_embedding, cur_image_embedding
            return (
                past_image_embedding + action_temporal_feat,
                cur_image_embedding + action_temporal_feat,
            )
        return action_temporal_feat, action_temporal_feat

    def forward(
        self,
        cur_action: Tensor,
        cur_image_embedding: Tensor,
        past_action: Tensor,
        past_image_embedding: Tensor,
    ) -> Tensor:
        """All inputs are (batch, D). Returns the normalized (batch, action_dim) residual.

        Short-memory (stateless): the GRU starts from h_0 = 0 on every call, so
        each inference depends only on the current (past, current) two-frame pair.
        """
        residual, _ = self._forward_impl(
            cur_action, cur_image_embedding, past_action, past_image_embedding, None
        )
        return residual

    def forward_with_hidden(
        self,
        cur_action: Tensor,
        cur_image_embedding: Tensor,
        past_action: Tensor,
        past_image_embedding: Tensor,
        h_prev: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        """Stateful forward returning ``(residual, h_new)``.

        ``h_prev=None`` reproduces short memory (h_0 = 0). Passing the hidden
        state from the previous call enables long memory: the GRU resumes from
        ``h_prev`` and the caller keeps ``h_new`` for the next step. Both are
        ``(batch, hidden)``.
        """
        return self._forward_impl(
            cur_action, cur_image_embedding, past_action, past_image_embedding, h_prev
        )

    def _forward_impl(
        self,
        cur_action: Tensor,
        cur_image_embedding: Tensor,
        past_action: Tensor,
        past_image_embedding: Tensor,
        h_prev: Optional[Tensor],
    ) -> tuple[Tensor, Tensor]:
        past_step, cur_step = self._build_steps(
            cur_action, cur_image_embedding, past_action, past_image_embedding
        )
        seq = torch.stack([past_step, cur_step], dim=1)  # (batch, 2, image_embedding_dim)

        if h_prev is not None and h_prev.dim() == 2:
            h_prev = h_prev.unsqueeze(0)  # (num_layers, batch, hidden)
        _, h_n = self.gru(seq, h_prev)
        h_new = h_n[-1]  # (batch, hidden)
        return self.head(h_new), h_new

    def _step_input(
        self,
        cur_action: Tensor,
        cur_image_embedding: Tensor,
        past_action: Tensor,
    ) -> Tensor:
        """Build the single GRU input x_t for one timestep (trajectory mode).

        Per-frame analogue of ``_build_steps``: instead of a two-step
        (past, current) pair sharing one action feature, it emits the current
        frame's input ``cur_image_embedding + action_feat`` (or the
        corresponding modality-only variant). Long-range context is then
        supplied by the GRU's own hidden state rather than by re-feeding the
        past frame.
        """
        if self.action_cnn is not None:
            action_feat = self.action_cnn(past_action, cur_action)  # (batch, emb)
        else:
            action_feat = None

        if self.config.use_image:
            if action_feat is None:
                return cur_image_embedding
            return cur_image_embedding + action_feat
        return action_feat

    def forward_step(
        self,
        cur_action: Tensor,
        cur_image_embedding: Tensor,
        past_action: Tensor,
        h_prev: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        """One GRU step for online long-memory deployment.

        ``cur_action``/``past_action`` are ``(batch, action_dim)`` (``past`` is
        the ``past_offset``-lagged action), ``cur_image_embedding`` is
        ``(batch, emb)``, and ``h_prev`` is ``(num_layers, batch, hidden)`` or
        ``None`` (h_0 = 0). Returns ``(residual (batch, action_dim), h_new)``
        where ``h_new`` has the same shape as ``h_prev`` for the next step.
        """
        x = self._step_input(cur_action, cur_image_embedding, past_action)
        out, h_new = self.gru(x.unsqueeze(1), h_prev)  # (batch, 1, hidden), h_new
        return self.head(out[:, 0]), h_new

    def forward_sequence(
        self,
        actions: Optional[Tensor],
        embeddings: Optional[Tensor],
        past_offset: int,
    ) -> Tensor:
        """Trajectory forward: unroll the GRU over a full episode.

        ``actions`` is ``(batch, seq_len, action_dim)`` (or ``None`` for the
        image-only ablation) and ``embeddings`` is ``(batch, seq_len, emb)`` (or
        ``None`` for the no-image ablation). The GRU starts from h_0 = 0 and
        runs over the whole sequence, returning per-step residuals
        ``(batch, seq_len, action_dim)``. At step ``t`` the action encoder's
        past frame is ``actions[:, t - past_offset]``, clamped to the episode
        start.
        """
        batch, seq_len = (embeddings if embeddings is not None else actions).shape[:2]
        device = (embeddings if embeddings is not None else actions).device

        if self.action_cnn is not None:
            idx = torch.arange(seq_len, device=device)
            past_idx = (idx - past_offset).clamp(min=0)
            feat = self.action_cnn(
                actions[:, past_idx].reshape(batch * seq_len, -1),
                actions.reshape(batch * seq_len, -1),
            ).reshape(batch, seq_len, -1)  # (batch, seq_len, emb)
        else:
            feat = None

        if self.config.use_image:
            x = embeddings if feat is None else embeddings + feat
        else:
            x = feat

        out, _ = self.gru(x)  # (batch, seq_len, hidden)
        return self.head(out)  # (batch, seq_len, action_dim)

    def forward_with_gates(
        self,
        cur_action: Tensor,
        cur_image_embedding: Tensor,
        past_action: Tensor,
        past_image_embedding: Tensor,
        h_prev: Optional[Tensor] = None,
    ) -> tuple[Tensor, dict[str, Tensor], Tensor]:
        """Same computation as forward(), but unrolls the 2-step GRU manually so
        the internal gate activations can be inspected. Returns
        (residual, gates, hidden):
          residual — (batch, action_dim), numerically equivalent to forward()
          gates    — dict of (batch, 2, hidden) tensors for "r" (reset gate),
                     "z" (update gate), "n" (candidate); dim 1 = [past, current]
          hidden   — (batch, hidden) final hidden state
        Only single-layer GRUs are supported.
        """
        if self.config.gru_num_layers != 1:
            raise NotImplementedError("gate monitoring only supports gru_num_layers == 1")

        steps = list(self._build_steps(
            cur_action, cur_image_embedding, past_action, past_image_embedding
        ))

        w_ih, w_hh = self.gru.weight_ih_l0, self.gru.weight_hh_l0
        b_ih, b_hh = self.gru.bias_ih_l0, self.gru.bias_hh_l0

        batch = steps[0].shape[0]
        if h_prev is None:
            h = torch.zeros(batch, self.config.gru_hidden_size,
                            dtype=steps[0].dtype, device=steps[0].device)
        else:
            h = h_prev
        gates: dict[str, list[Tensor]] = {"r": [], "z": [], "n": []}
        for x in steps:
            gi = F.linear(x, w_ih, b_ih)
            gh = F.linear(h, w_hh, b_hh)
            i_r, i_z, i_n = gi.chunk(3, dim=-1)
            h_r, h_z, h_n = gh.chunk(3, dim=-1)
            r = torch.sigmoid(i_r + h_r)
            z = torch.sigmoid(i_z + h_z)
            n = torch.tanh(i_n + r * h_n)
            h = (1 - z) * n + z * h
            gates["r"].append(r)
            gates["z"].append(z)
            gates["n"].append(n)

        stacked = {k: torch.stack(v, dim=1) for k, v in gates.items()}
        return self.head(h), stacked, h


def save(path: str, model: GRUCompensator) -> None:
    torch.save({"model_state_dict": model.state_dict(), "config": dataclasses.asdict(model.config)}, path)


def load(path: str, map_location: Optional[str] = None) -> GRUCompensator:
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    config = CompensatorConfig(**checkpoint["config"])
    model = GRUCompensator(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model
