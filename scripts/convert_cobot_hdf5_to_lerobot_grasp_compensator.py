"""Convert compensate HDF5 episodes (from
trans_data_phproxy_torque_origact_trialtorque_fvis_grasp_compensate.py, then
augmented in-place by scripts/tools/precompute_vla_actions_compensator.py) to a
LeRobot dataset for training the GRU action compensator.

Key points:
  - REPO_NAME = aloha_real/box_grasp_compensator
  - No raw image feature: the frozen SigLIP/PaliGemma cam_high embedding was
    already precomputed by precompute_vla_actions_compensator.py, so the
    compensator dataset only needs vectors (state/actions/embeddings), and
    training never needs to decode video frames.
  - actions       : ORIGINAL (non-IK-modified) 12-dim joint actions, reconstructed
                    to 14-dim by inserting zeros at gripper positions 6 and 13.
  - new_actions   : IK-modified 12-dim actions, reconstructed to 14-dim the same way.
  - vla_pred_actions : 14-dim, already produced by the precompute step.
  - siglip_embedding : 2048-dim, already produced by the precompute step (read from the
                       HDF5 "siglip_image_embedding" dataset, but stored under a LeRobot
                       feature key WITHOUT "image" in it — lerobot's compute_stats.py
                       does a substring check (`if "image" in fkey`) and misclassifies
                       any feature whose name contains "image" as an image feature,
                       expecting (3,1,1)-shaped per-channel stats regardless of its
                       declared dtype, which crashes save_episode() for a 2048-dim vector).
"""
import h5py
import shutil

from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import tyro
import torch
import os
import numpy as np

REPO_NAME = "aloha_real/box_grasp_compensator"


def main(
    *,
    input_dir: str = "data/box_trialtorque_grasp_fvis_comp",
    start_ep: int = 0,
    end_ep: int = 80,
    push_to_hub: bool = False,
):
    data_prefix = "episode_"

    # Clean up any existing dataset
    output_path = HF_LEROBOT_HOME / REPO_NAME
    if output_path.exists():
        shutil.rmtree(output_path)

    dataset = LeRobotDataset.create(
        repo_id=REPO_NAME,
        robot_type="panda",
        fps=30,
        features={
            "observation.state": {
                "dtype": "float32",
                "shape": (14,),
                "names": ["state"],
            },
            "actions": {
                "dtype": "float32",
                "shape": (14,),
                "names": ["actions"],
            },
            "new_actions": {
                "dtype": "float32",
                "shape": (14,),
                "names": ["new_actions"],
            },
            "vla_pred_actions": {
                "dtype": "float32",
                "shape": (14,),
                "names": ["vla_pred_actions"],
            },
            "siglip_embedding": {
                "dtype": "float32",
                "shape": (2048,),
                "names": ["siglip_embedding"],
            },
        },
    )

    task_data = "grasp the box, rotate it until the white tag is on the top surface, and place it down"

    for episode in range(start_ep, end_ep):
        file = os.path.join(input_dir, data_prefix + str(episode) + ".hdf5")
        if not os.path.exists(file):
            print(f"Skipping missing episode file: {file}")
            continue
        print(f"Current Episode: {episode}")
        with h5py.File(file, "r") as h5file:
            if "vla_pred_actions" not in h5file or "siglip_image_embedding" not in h5file:
                raise RuntimeError(
                    f"{file} is missing vla_pred_actions/siglip_image_embedding — "
                    f"run scripts/tools/precompute_vla_actions_compensator.py first."
                )

            actions_12d = h5file["actions"][:]  # (N, 12) original actions
            new_actions_12d = h5file["new_actions"][:]  # (N, 12) IK-modified actions
            qpos_14d = h5file["observations"]["state"][:]  # (N, 14) original qpos
            vla_pred_actions_14d = h5file["vla_pred_actions"][:]  # (N, 14)
            # HDF5 dataset key stays "siglip_image_embedding" (unaffected by the
            # lerobot naming bug below); only the LeRobot feature key is renamed.
            siglip_embedding_arr = h5file["siglip_image_embedding"][:]  # (N, 2048)
            # HDF5 has 6-dim labels; only dims 0,1,2 are meaningful
            subtask_3d = h5file["subtask_label"][:]  # (N, 6)

            episode_length = qpos_14d.shape[0]

            def to_14d(actions_12d_step):
                t_actions_12d = torch.FloatTensor(actions_12d_step)
                t_actions = torch.zeros(14)
                t_actions[0:6] = t_actions_12d[0:6]
                t_actions[7:13] = t_actions_12d[6:12]
                return t_actions

            region_counter = 0
            region_start = 0
            region_complete = 0

            for step in range(episode_length):
                t_qpos = torch.FloatTensor(qpos_14d[step])
                t_actions = to_14d(actions_12d[step])
                t_new_actions = to_14d(new_actions_12d[step])
                t_vla_pred_actions = torch.FloatTensor(vla_pred_actions_14d[step])
                t_siglip_embedding = torch.FloatTensor(siglip_embedding_arr[step])

                t_subtask = torch.FloatTensor(subtask_3d[step, :3])  # 3-dim

                if step > 0:
                    if t_subtask[1] == 1 and region_start == 0:
                        region_counter += 1
                        region_start = 1
                    elif t_subtask[1] == 0 and region_start == 1:
                        region_start = 0
                        region_complete += 1
                if region_complete == 0:
                    task_data = "grasp the box gentlely to the center of the table."
                if region_complete == 1 and episode < 40:
                    task_data = "grasp the box firmly to the center of the table."
                if region_complete == 1 and episode >= 40:
                    task_data = "grasp the box lightly to the center of the table."
                if episode < 40 and region_complete == 2:
                    task_data = "task finished, hold at the current position."
                if episode >= 40 and region_complete == 2:
                    task_data = "grasp the box firmly to the center of the table."
                if episode >= 40 and region_complete == 3:
                    task_data = "task finished, hold at the current position."

                dataset.add_frame(
                    {
                        "observation.state": t_qpos,
                        "actions": t_actions,
                        "new_actions": t_new_actions,
                        "vla_pred_actions": t_vla_pred_actions,
                        "siglip_embedding": t_siglip_embedding,
                        "task": task_data,
                    }
                )
            dataset.save_episode()


if __name__ == "__main__":
    tyro.cli(main)
