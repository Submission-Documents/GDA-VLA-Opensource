from typing import List, Optional  # noqa: UP035

import einops
import numpy as np
from openpi_client import image_tools
from openpi_client.runtime import environment as _environment
from typing_extensions import override

from examples.aloha_real import real_env_cobot as _real_env


class AlohaRealEnvironment(_environment.Environment):
    """An environment for an Aloha robot on real hardware."""

    def __init__(
        self,
        reset_position: Optional[List[float]] = None,  # noqa: UP006,UP007
        render_height: int = 224,
        render_width: int = 224,
        urdf_path: Optional[str] = None,
        gate_threshold: float = 0.01,
    ) -> None:
        self._env = _real_env.make_real_env(
            init_node=True, reset_position=reset_position, urdf_path=urdf_path, gate_threshold=gate_threshold
        )
        self._render_height = render_height
        self._render_width = render_width

        self._ts = None

    @override
    def reset(self) -> None:
        self._ts = self._env.reset()

    @override
    def is_episode_complete(self) -> bool:
        return False

    @override
    def get_observation(self) -> dict:
        if self._ts is None:
            raise RuntimeError("Timestep is not set. Call reset() first.")

        obs = self._ts.observation
        if not obs:
            return False

        # Only keep cam_high — training data only has cam_high, wrist cameras
        # were discarded by convert_cobot_hdf5_to_lerobot_onlyhigh_rotate_vfpprox.py.
        # CobotInputs will fill missing wrist cameras with black images + mask=False,
        # matching what the model saw during training.
        images = {}
        for cam_name in list(obs["images"].keys()):
            if "_depth" in cam_name:
                continue
            if cam_name != "cam_high":
                continue
            img = image_tools.convert_to_uint8(
                image_tools.resize_with_pad(obs["images"][cam_name], self._render_height, self._render_width)
            )
            images[cam_name] = einops.rearrange(img, "h w c -> c h w")

        # Zero out gripper dimensions (indices 6 and 13) to match training data,
        # where convert_cobot_hdf5_to_lerobot_onlyhigh_rotate_vfpprox.py sets them to 0.
        state = np.array(obs["qpos"], dtype=np.float32).copy()
        state[6] = 0.0   # left gripper
        state[13] = 0.0  # right gripper

        return {
            "state": state,
            "images": images,
            "penetration": obs.get("penetration", np.zeros(6, dtype=np.float32)),
        }

    @override
    def apply_action(self, action: dict) -> None:
        self._ts = self._env.step(action["actions"])
