"""Build aloha_real/box_grasp_fvisbase from front-camera frames, joint states and HDF5 actions targets."""
import h5py
import shutil

from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import tyro
import torch
import os
import numpy as np

REPO_NAME = "aloha_real/box_grasp_fvisbase"


def main(
    im_height: int = 480,
    im_width: int = 640,
    *,
    input_dir: str = "data/box_trialtorque_grasp_fvis_processed",
    push_to_hub: bool = False,
):
    tot_episode = 80
    file_path = input_dir
    data_prefix = 'episode_'

    # Probe first episode for image dimensions
    episode = 0
    probe_file = os.path.join(file_path, data_prefix + str(episode) + ".hdf5")
    with h5py.File(probe_file, 'r') as h5file:
        print("Dataset keys:", list(h5file.keys()))
        d_cam_high = np.array(h5file['observations']['images']['cam_high'])
        episode_length, im_height, im_width, _ = d_cam_high.shape

    # Clean up any existing dataset
    output_path = HF_LEROBOT_HOME / REPO_NAME
    if output_path.exists():
        shutil.rmtree(output_path)

    dataset = LeRobotDataset.create(
        repo_id=REPO_NAME,
        robot_type="panda",
        fps=30,
        features={
            "observation.images.camera_high": {
                "dtype": "image",
                "shape": (im_height, im_width, 3),
                "names": ["height", "width", "channel"],
            },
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
            # NOTE: no penetration — the training config does not use it
        },
        image_writer_threads=10,
        image_writer_processes=5,
    )

    task_data = (
        "grasp the box, rotate it until the white tag is on the top surface, and place it down"
    )

    for episode in range(tot_episode):
        file = os.path.join(file_path, data_prefix + str(episode) + ".hdf5")
        print(f'Current Episode: {episode}')
        with h5py.File(file, 'r') as h5file:
            print("  keys:", list(h5file.keys()))

            actions_12d   = h5file['actions'][:]          # (N, 12) original actions
            qpos_14d      = h5file['observations']['state'][:]  # (N, 14) original qpos
            cam_high      = h5file['observations']['images']['cam_high']
            # HDF5 has 6-dim labels; only dims 0,1,2 are meaningful
            subtask_3d    = h5file['subtask_label'][:]    # (N, 6)

            episode_length, im_height, im_width, _ = cam_high.shape

            region_counter = 0
            region_start = 0
            region_complete = 0

            for step in range(episode_length):
                t_cam_high = torch.FloatTensor(cam_high[step]) / 255
                t_qpos     = torch.FloatTensor(qpos_14d[step])          # 14-dim state

                # Reconstruct 14-dim action from 12-dim (insert 0 at gripper indices 6, 13)
                t_actions_12d = torch.FloatTensor(actions_12d[step])
                t_actions = torch.zeros(14)
                t_actions[0:6]  = t_actions_12d[0:6]
                t_actions[7:13] = t_actions_12d[6:12]

                # Only keep the 3 meaningful dims: free_space, operating, accomplish_progress
                t_subtask = torch.FloatTensor(subtask_3d[step, :3])    # 3-dim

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
                        "observation.images.camera_high": t_cam_high,
                        "observation.state":              t_qpos,
                        "actions":                        t_actions,
                        "task":                           task_data,
                    }
                )
            dataset.save_episode()


if __name__ == "__main__":
    tyro.cli(main)
