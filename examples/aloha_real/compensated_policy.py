"""Client-side wrapper that adds the GRU action compensator's correction on
top of an inner policy's (typically ActionChunkBroker-wrapped VLA) output.

Placed in examples/aloha_real/ rather than packages/openpi-client/ because the
compensator depends on torch + openpi.models_pytorch, and openpi-client is
deliberately dependency-minimal (no torch/jax) so it stays lightweight on the
robot control machine. To preserve that, torch and openpi.models_pytorch are
imported lazily inside CompensatedPolicy, only when --compensator_dir is
actually passed — main.py's default (no compensator) path needs neither.

No separate vision encoder runs here: "image_embedding" (frozen, pooled
PaliGemma/SigLIP features) is already present in the inner policy's response
thanks to the Pi0.sample_actions_with_attn / Policy.infer model-code change —
this wrapper just reads it off the dict.
"""

from __future__ import annotations

import logging
import pathlib

import numpy as np
from typing_extensions import override

from openpi_client import base_policy as _base_policy

from examples.aloha_real import constants


def _strip_gripper(x14: np.ndarray) -> np.ndarray:
    return np.concatenate([x14[0:6], x14[7:13]])


class CompensatedPolicy(_base_policy.BasePolicy):
    """Wraps an inner BasePolicy (e.g. ActionChunkBroker(WebsocketClientPolicy(...))).

    Maintains a rolling history of (action, image_embedding) so it can look up
    the ~past_offset-steps-before frame at every tick, even though the inner
    VLA policy itself is typically only re-queried once per action chunk. No
    jitter at deployment — exact past_offset, clamped to the start of history.
    """

    def __init__(self, inner_policy: _base_policy.BasePolicy, compensator_dir: str,
                 past_offset: int = constants.PAST_OFFSET, device: str = "cuda", memory_mode: str = "long"):
        # Imported lazily: torch + openpi.models_pytorch are not part of
        # examples/aloha_real's minimal requirements.txt (see module docstring),
        # so only pull them in if the compensator is actually requested.
        import torch
        from openpi.models_pytorch import gru_compensator
        from openpi.shared import normalize

        self._inner_policy = inner_policy
        self._past_offset = past_offset
        self._device = device
        self._memory_mode = memory_mode
        self._hidden_state = None

        self._model = gru_compensator.load(str(pathlib.Path(compensator_dir) / "model.pt"), map_location=device)
        self._model.to(device).eval()
        self._norm_stats = normalize.load(str(pathlib.Path(compensator_dir) / "assets"))["compensator_delta"]
        self._mean = torch.tensor(self._norm_stats.mean, dtype=torch.float32, device=device)
        self._std = torch.tensor(self._norm_stats.std, dtype=torch.float32, device=device)

        self._history: list[tuple[np.ndarray, np.ndarray]] = []

    @override
    def reset(self) -> None:
        self._inner_policy.reset()
        self._history = []
        self._hidden_state = None

    @override
    def infer(self, obs: dict) -> dict:
        import torch

        result = self._inner_policy.infer(obs)

        cur_action_14d = np.asarray(result["actions"], dtype=np.float32)
        image_embedding = result.get("image_embedding", None)
        if image_embedding is None:
            logging.warning("CompensatedPolicy: inner policy response has no 'image_embedding'; "
                             "returning uncompensated action.")
            self._history.append((cur_action_14d, None))
            return result
        image_embedding = np.asarray(image_embedding, dtype=np.float32).reshape(-1)

        self._history.append((cur_action_14d, image_embedding))
        past_idx = max(0, len(self._history) - 1 - self._past_offset)
        past_action_14d, past_image_embedding = self._history[past_idx]
        if past_image_embedding is None:
            past_image_embedding = image_embedding

        with torch.no_grad():
            cur_action = torch.from_numpy(_strip_gripper(cur_action_14d)).float().unsqueeze(0).to(self._device)
            past_action = torch.from_numpy(_strip_gripper(past_action_14d)).float().unsqueeze(0).to(self._device)
            cur_emb = torch.from_numpy(image_embedding).float().unsqueeze(0).to(self._device)
            past_emb = torch.from_numpy(past_image_embedding).float().unsqueeze(0).to(self._device)

            if self._memory_mode == "long":
                residual, self._hidden_state = self._model.forward_step(
                    cur_action, cur_emb, past_action, self._hidden_state
                )
                normalized_pred = residual[0]
            else:
                normalized_pred = self._model(cur_action, cur_emb, past_action, past_emb)[0]
            correction_12d = (normalized_pred * (self._std + 1e-6) + self._mean).cpu().numpy()

        corrected = cur_action_14d.copy()
        corrected[0:6] += correction_12d[0:6]
        corrected[7:13] += correction_12d[6:12]

        result = dict(result)
        result["actions"] = corrected
        return result
