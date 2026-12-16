"""Convert 80 phase-segmented rotation episodes for direct imitation by the VLA."""

from pathlib import Path

import h5py
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset
import torch
import tyro

REPO_NAME = "aloha_real/box_rotate_fvis_abladir"
PROMPT = "grasp the box, rotate it until the white tag is on the top surface, and place it down."
NUM_EPISODES = 80


def _check_episode(path: Path) -> tuple[int, int, int]:
    with h5py.File(path, "r") as episode:
        if "grasp_depth_offset_m" in episode.attrs:
            raise ValueError(f"{path} is a whole-trajectory variant. Use the phase-segmented rotation episodes.")
        camera = episode["observations/images/cam_high"]
        if camera.ndim != 4 or camera.shape[-1] != 3 or camera.shape[0] == 0:
            raise ValueError(f"{path} requires nonempty RGB frames in (time, height, width, 3) order.")
        n = camera.shape[0]
        if episode["observations/state"].shape != (n, 14) or episode["new_actions"].shape != (n, 12):
            raise ValueError(f"{path} requires one 14-channel state and 12-joint target per camera frame.")
        return camera.shape[1:]


def main(*, input_dir: str = "data/box_trialtorque_rotate_fvis_comp"):
    """Use the output of the rotation *_compensate.py labeler, before or after feature caching."""
    paths = [Path(input_dir) / f"episode_{i}.hdf5" for i in range(NUM_EPISODES)]
    # Validate the inputs before creating a partial LeRobot dataset.
    shapes = {_check_episode(path) for path in paths}
    if len(shapes) != 1:
        raise ValueError("All rotation episodes must have the same front-camera resolution.")
    output = HF_LEROBOT_HOME / REPO_NAME
    if output.exists():
        raise FileExistsError(f"Dataset already exists at {output}. Use a fresh LeRobot cache to rebuild it.")

    dataset = LeRobotDataset.create(
        repo_id=REPO_NAME,
        robot_type="panda",
        fps=30,
        features={
            "observation.images.camera_high": {
                "dtype": "image", "shape": shapes.pop(), "names": ["height", "width", "channel"]
            },
            "observation.state": {"dtype": "float32", "shape": (14,), "names": ["state"]},
            "actions": {"dtype": "float32", "shape": (14,), "names": ["actions"]},
        },
        image_writer_threads=10,
        image_writer_processes=5,
    )
    for path in paths:
        with h5py.File(path, "r") as episode:
            frames = episode["observations/images/cam_high"]
            states = torch.as_tensor(episode["observations/state"][:], dtype=torch.float32)
            # Imitate the absolute IK-adjusted action, with zero gripper targets at 6 and 13.
            targets = torch.as_tensor(episode["new_actions"][:], dtype=torch.float32)
            actions = torch.zeros((len(targets), 14), dtype=torch.float32)
            actions[:, :6] = targets[:, :6]
            actions[:, 7:13] = targets[:, 6:]
            for t in range(len(frames)):
                dataset.add_frame({
                    "observation.images.camera_high": torch.as_tensor(frames[t], dtype=torch.float32) / 255,
                    "observation.state": states[t],
                    "actions": actions[t],
                    "task": PROMPT,
                })
            dataset.save_episode()


if __name__ == "__main__":
    tyro.cli(main)
