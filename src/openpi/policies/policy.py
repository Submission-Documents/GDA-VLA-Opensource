from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
    ):
        """Initialize the Policy.

        Args:
            model: The model to use for action sampling.
            rng: Random number generator key for JAX models. Ignored for PyTorch models.
            transforms: Input data transformations to apply before inference.
            output_transforms: Output data transformations to apply after inference.
            sample_kwargs: Additional keyword arguments to pass to model.sample_actions.
            metadata: Additional metadata to store with the policy.
            pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda:0").
                          Only relevant when is_pytorch=True.
            is_pytorch: Whether the model is a PyTorch model. If False, assumes JAX model.
        """
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device

        if self._is_pytorch_model:
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            if getattr(model, 'return_attention', False):
                self._sample_actions = model.sample_actions_with_attn
            else:
                self._sample_actions = model.sample_actions
        else:
            if getattr(model, 'return_attention', False):
                self._sample_actions = nnx_utils.module_jit(model.sample_actions_with_attn)
            else:
                self._sample_actions = nnx_utils.module_jit(model.sample_actions)

            # JAX model setup
            self._rng = rng or jax.random.key(0)

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:  # type: ignore[misc]
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)
        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            sample_rng_or_pytorch_device = self._pytorch_device

        # Prepare kwargs for sample_actions
        sample_kwargs = dict(self._sample_kwargs)
        if hasattr(self._model, 'use_force') and self._model.use_force:
            if "penetration" in inputs:
                sample_kwargs["penetration"] = inputs["penetration"]
            else:
                # 默认零向量
                # pi0_vfp 的 penetration 维度是 action_dim (32)，pi0_vfp_mod 是 6，pi0_phproxy 是 100
                if hasattr(self._model, 'pi0_phproxy') and self._model.pi0_phproxy:
                    pen_dim = 100
                elif hasattr(self._model, 'pi0_vfp_mod') and self._model.pi0_vfp_mod:
                    pen_dim = 6
                else:
                    pen_dim = self._model.action_dim
                pen_shape = (inputs["state"].shape[0], pen_dim)
                if self._is_pytorch_model:
                    sample_kwargs["penetration"] = torch.zeros(pen_shape, device=self._pytorch_device)
                else:
                    sample_kwargs["penetration"] = jnp.zeros(pen_shape)
        
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            sample_kwargs["noise"] = noise

        observation = _model.Observation.from_dict(inputs)
        start_time = time.monotonic()
        result = self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs)
        if isinstance(result, tuple):
            if len(result) == 4:
                actions, pred_subtask, attn_map, image_embedding = result
                outputs = {"state": inputs["state"], "actions": actions,
                           "attention_map": attn_map.astype(jnp.float32),
                           "image_embedding": image_embedding.astype(jnp.float32)}
                if pred_subtask is not None:
                    outputs["subtask_label"] = pred_subtask.astype(jnp.float32)
            elif len(result) == 3:
                actions, pred_subtask, attn_map = result
                outputs = {"state": inputs["state"], "actions": actions,
                           "attention_map": attn_map.astype(jnp.float32)}
                if pred_subtask is not None:
                    outputs["subtask_label"] = pred_subtask.astype(jnp.float32)
            else:
                actions, pred_subtask = result
                outputs = {"state": inputs["state"], "actions": actions,
                           "subtask_label": pred_subtask.astype(jnp.float32)}
        else:
            outputs = {"state": inputs["state"], "actions": result}
        model_time = time.monotonic() - start_time
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        # Broadcast subtask_label to (action_horizon, N) so ActionChunkBroker
        # can safely index [cur_step, ...] without out-of-bounds.
        if "subtask_label" in outputs:
            sl = outputs["subtask_label"]
            if sl.ndim == 1:
                sl = sl[None, :]
            if sl.shape[0] == 1:
                outputs["subtask_label"] = np.broadcast_to(
                    sl, (self._model.action_horizon, sl.shape[1])).copy()

        # Broadcast attention_map to (action_horizon, T) for the same reason.
        if "attention_map" in outputs:
            am = outputs["attention_map"]
            if am.ndim == 1:
                am = am[None, :]
            if am.shape[0] == 1:
                outputs["attention_map"] = np.broadcast_to(
                    am, (self._model.action_horizon, am.shape[1])).copy()

        # Broadcast image_embedding to (action_horizon, pali_width) for the same reason.
        if "image_embedding" in outputs:
            ie = outputs["image_embedding"]
            if ie.ndim == 1:
                ie = ie[None, :]
            if ie.shape[0] == 1:
                outputs["image_embedding"] = np.broadcast_to(
                    ie, (self._model.action_horizon, ie.shape[1])).copy()

        outputs = self._output_transform(outputs)
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results
