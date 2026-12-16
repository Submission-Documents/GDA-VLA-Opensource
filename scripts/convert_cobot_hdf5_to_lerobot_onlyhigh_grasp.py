"""Convert raw episodes 0 through 79 for the plain grasp baselines."""

import h5py
import shutil

from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import tyro
import torch
import os

REPO_NAME = "aloha_real/box_grasp"  # Name of the output dataset, also used for the Hugging Face Hub


def main(im_height: int=480, im_width: int=640, obs_shape: int=48, action_shape: int=12, *, input_dir: str = "data/torque_box_grasp", push_to_hub: bool = False):
    tot_episode = 80
    file_path = input_dir
    data_prefix = 'episode_'
    with h5py.File(os.path.join(file_path, 'episode_0.hdf5'), 'r') as h5file:
        _, im_height, im_width, _ = h5file['observations/images/cam_high'].shape
        obs_shape = h5file['observations/qpos'].shape[1]
        action_shape = h5file['action'].shape[1]

    # Clean up any existing dataset in the output directory
    output_path = HF_LEROBOT_HOME / REPO_NAME
    if output_path.exists():
        shutil.rmtree(output_path)

    # Create LeRobot dataset, define features to store
    # OpenPi assumes that proprio is stored in `state` and actions in `action`
    # LeRobot assumes that dtype of image data is `image`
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
                "shape": (obs_shape,),
                "names": ["state"],
            },
            "actions": {
                "dtype": "float32",
                "shape": (action_shape,),
                "names": ["actions"],
            },
        },
        image_writer_threads=10,
        image_writer_processes=5,
    )

    for episode in range(tot_episode):
        file = os.path.join(file_path, data_prefix + str(episode) + ".hdf5")
        with h5py.File(file, 'r') as h5file:
            print('episode num:{}'.format(episode))
            print("数据集列表:", list(h5file.keys()))

            # 读取特定数据集
            dataset1 = h5file['action']  # 替换为实际数据集名
            actions = dataset1[:]  # 完整加载到内存
            dataset3 = h5file['observations']  # 替换为实际数据集名

            images = dataset3['images']
            qpos = dataset3['qpos']

            cam_high = images['cam_high']
            episode_length, im_height, im_width, _ = cam_high.shape

            task_data = "grasp the box to center of the table"
            for step in range(episode_length):
                t_cam_high = torch.FloatTensor(cam_high[step]) / 255
                t_qpos = torch.FloatTensor(qpos[step])
                t_actions = torch.FloatTensor(actions[step])

                dataset.add_frame(
                    {
                        "observation.images.camera_high": t_cam_high,
                        "observation.state": t_qpos,
                        "actions": t_actions,
                        "task": task_data,
                    }
                )
            dataset.save_episode()



if __name__ == "__main__":
    tyro.cli(main)