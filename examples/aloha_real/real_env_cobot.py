# Ignore lint errors because this file is mostly copied from ACT (https://github.com/tonyzhaozh/act).
# ruff: noqa
import collections
import time
from typing import Optional, List
import dm_env
import sys
import signal

import numpy as np

from examples.aloha_real import constants
from examples.aloha_real.joint_feedback import GateRejected
# from examples.aloha_real import robot_utils_cobot as robot_utils
import rospy
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Header, Float64MultiArray
from cv_bridge import CvBridge
from collections import deque
from examples.aloha_real.robot_utils_cobot import cobot_ros_interface, get_arguments

# This is the reset position that is used by the standard Aloha runtime.
DEFAULT_RESET_POSITION = [-5.30105710e-01, 2.07848740e+00, -3.66079777e-01, -4.78558689e-01, -1.15097260e+00, 1.03565030e-01, -2.80000007e-04]
DEFAULT_RESET_POSITION_RIGHT = [5.23738682e-01, 2.07039636e+00, -3.82686466e-01, 6.09301448e-01, -1.15172267e+00, -1.00425109e-01, 3.49999988e-04]

def signal_handler(sig, frame):
    print('You pressed Ctrl+C!')
    sys.exit(0)

class RealEnv:
    """
    Environment for real robot bi-manual manipulation
    Action space:      [left_arm_qpos (6),             # absolute joint position
                        left_gripper_positions (1),    # normalized gripper position (0: close, 1: open)
                        right_arm_qpos (6),            # absolute joint position
                        right_gripper_positions (1),]  # normalized gripper position (0: close, 1: open)

    Observation space: {"qpos": Concat[ left_arm_qpos (6),          # absolute joint position
                                        left_gripper_position (1),  # normalized gripper position (0: close, 1: open)
                                        right_arm_qpos (6),         # absolute joint position
                                        right_gripper_qpos (1)]     # normalized gripper position (0: close, 1: open)
                        "qvel": Concat[ left_arm_qvel (6),         # absolute joint velocity (rad)
                                        left_gripper_velocity (1),  # normalized gripper velocity (pos: opening, neg: closing)
                                        right_arm_qvel (6),         # absolute joint velocity (rad)
                                        right_gripper_qvel (1)]     # normalized gripper velocity (pos: opening, neg: closing)
                        "images": {"cam_high": (480x640x3),        # h, w, c, dtype='uint8'
                                   "cam_low": (480x640x3),         # h, w, c, dtype='uint8'
                                   "cam_left_wrist": (480x640x3),  # h, w, c, dtype='uint8'
                                   "cam_right_wrist": (480x640x3)} # h, w, c, dtype='uint8'
    """

    def __init__(
        self, init_node, *, reset_position: Optional[List[float]] = None, setup_robots: bool = True,
        urdf_path: Optional[str] = None, gate_threshold: float = 0.01,
    ):
        self._gate = None
        self._urdf_path = urdf_path
        self._gate_threshold = gate_threshold
        self._reset_position = reset_position[:6] if reset_position else DEFAULT_RESET_POSITION

        signal.signal(signal.SIGINT, signal_handler)
        self.args = get_arguments()
        self.cobot_interface = cobot_ros_interface(self.args)

        self.master_arm_left_publisher = rospy.Publisher('/master/joint_left', JointState, queue_size=10)
        self.master_arm_right_publisher = rospy.Publisher('/master/joint_right', JointState, queue_size=10)

        # penetration dim is auto-detected from the first ROS message.
        # - force_proxy (real_time_penetration.py) publishes 12-dim
        # - vfp_proxy   (real_time_penetration_vfp.py) publishes 6-dim
        # Start with a sentinel that signals "not yet received".
        self._penetration_dim = None
        self._latest_penetration = np.zeros(0, dtype=np.float32)
        self._penetration_subscriber = rospy.Subscriber(
            '/cobot/penetration',
            Float64MultiArray,
            self._penetration_callback,
            queue_size=20)
        # 等待首次penetration消息
        self._wait_for_penetration(timeout=5.0)
    
    def _penetration_callback(self, msg):
        """接收 penetration 数据，自动适配 6-dim 或 12-dim."""
        data = np.array(msg.data, dtype=np.float32)
        if self._penetration_dim is None:
            self._penetration_dim = len(data)
            print(f"[real_env_cobot] Detected penetration dim = {self._penetration_dim}")
        self._latest_penetration = data

    def _wait_for_penetration(self, timeout=5.0):
        start = time.time()
        while self._penetration_dim is None and time.time() - start < timeout:
            time.sleep(0.01)
        if self._penetration_dim is None:
            self._penetration_dim = 6
            self._latest_penetration = np.zeros(self._penetration_dim, dtype=np.float32)
            print(f"Warning: No penetration data received within {timeout}s, using zeros ({self._penetration_dim}-dim)")

    def get_qpos(self):
        left_qpos_raw = self.recorder_left.qpos
        right_qpos_raw = self.recorder_right.qpos
        left_arm_qpos = left_qpos_raw[:6]
        right_arm_qpos = right_qpos_raw[:6]
        left_gripper_qpos = [
            constants.PUPPET_GRIPPER_POSITION_NORMALIZE_FN(left_qpos_raw[6])
        ]  # this is position not joint
        right_gripper_qpos = [
            constants.PUPPET_GRIPPER_POSITION_NORMALIZE_FN(right_qpos_raw[6])
        ]  # this is position not joint
        return np.concatenate([left_arm_qpos, left_gripper_qpos, right_arm_qpos, right_gripper_qpos])

    def get_qvel(self):
        left_qvel_raw = self.recorder_left.qvel
        right_qvel_raw = self.recorder_right.qvel
        left_arm_qvel = left_qvel_raw[:6]
        right_arm_qvel = right_qvel_raw[:6]
        left_gripper_qvel = [constants.PUPPET_GRIPPER_VELOCITY_NORMALIZE_FN(left_qvel_raw[6])]
        right_gripper_qvel = [constants.PUPPET_GRIPPER_VELOCITY_NORMALIZE_FN(right_qvel_raw[6])]
        return np.concatenate([left_arm_qvel, left_gripper_qvel, right_arm_qvel, right_gripper_qvel])

    def get_effort(self):
        left_effort_raw = self.recorder_left.effort
        right_effort_raw = self.recorder_right.effort
        left_robot_effort = left_effort_raw[:7]
        right_robot_effort = right_effort_raw[:7]
        return np.concatenate([left_robot_effort, right_robot_effort])

    def get_images(self):
        return self.image_recorder.get_images()

    def set_gripper_pose(self, left_gripper_desired_pos_normalized, right_gripper_desired_pos_normalized):
        left_gripper_desired_joint = constants.PUPPET_GRIPPER_JOINT_UNNORMALIZE_FN(left_gripper_desired_pos_normalized)
        self.gripper_command.cmd = left_gripper_desired_joint
        self.puppet_bot_left.gripper.core.pub_single.publish(self.gripper_command)

        right_gripper_desired_joint = constants.PUPPET_GRIPPER_JOINT_UNNORMALIZE_FN(
            right_gripper_desired_pos_normalized
        )
        self.gripper_command.cmd = right_gripper_desired_joint
        self.puppet_bot_right.gripper.core.pub_single.publish(self.gripper_command)

    def _reset_joints(self):
        pass

    def _reset_gripper(self):
        """Set to position mode and do position resets: first close then open. Then change back to PWM mode

        NOTE: This diverges from the original Aloha code which first opens then closes the gripper. Pi internal aloha data
        was collected with the gripper starting in the open position. Leaving the grippers fully closed was also found to
        increase the frequency of motor faults.
        """
        pass

    def get_observation(self):
        res = self.cobot_interface.get_frame()
        while True:
            while not res:
                time.sleep(0.02)
                print('sync fail, no obs received')
                res = self.cobot_interface.get_frame()
            break
        
        (img_front, img_left, img_right, puppet_arm_left, puppet_arm_right, _, _) = res
        obs = collections.OrderedDict()
        obs["qpos"] = np.concatenate((np.array(puppet_arm_left.position), np.array(puppet_arm_right.position)), axis=0)
        obs["qvel"] = np.concatenate((np.array(puppet_arm_left.velocity), np.array(puppet_arm_right.velocity)), axis=0)
        obs["effort"] = np.concatenate((np.array(puppet_arm_left.effort), np.array(puppet_arm_right.effort)), axis=0)
        img_dict = dict()
        img_dict["cam_high"] = img_front
        img_dict["cam_left_wrist"] = img_left
        img_dict["cam_right_wrist"] = img_right
        obs["images"] = img_dict
        obs["penetration"] = self._latest_penetration.astype(np.float32)
        return obs

    def get_reward(self):
        return 0

    def reset(self, *, fake=False):
        return dm_env.TimeStep(
            step_type=dm_env.StepType.FIRST, reward=self.get_reward(), discount=None, observation=self.get_observation()
        )

    def step(self, action):
        action = np.array(action)
        action = action.tolist()
        state_len = int(len(action) / 2)
        left_action = action[:state_len]
        right_action = action[state_len:]
        self.move_arm(left_action, right_action)  #for testning
        time.sleep(constants.DT)
        return dm_env.TimeStep(
            step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation()
        )

    def move_arm(self, left_action, right_action):
        # RealEnvComp overrides this method and gates in its separate controller.
        # Keep Pinocchio out of that lightweight operator process.
        if self._gate is None:
            from examples.aloha_real.planar_gate import PlanarGate

            if not self._urdf_path:
                raise ValueError("Direct arm commands require the robot URDF. Pass --args.urdf PATH.")
            self._gate = PlanarGate(self._urdf_path, self._gate_threshold)

        command = np.asarray([*left_action, *right_action], dtype=np.float64)
        try:
            gated, _ = self._gate.apply_live(command, self.cobot_interface.joint_feedback)
        except (GateRejected, np.linalg.LinAlgError, RuntimeError, ValueError) as exc:
            rospy.logwarn_throttle(1.0, f"Withholding both arm commands: {exc}")
            return
        left_action, right_action = gated[:7].tolist(), gated[7:].tolist()

        joint_state_msg = JointState()
        joint_state_msg.header = Header()
        joint_state_msg.name = ['joint0', 'joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']

        cur_timestamp = rospy.Time.now()  # 设置时间戳

        joint_state_msg.header.stamp = cur_timestamp
        joint_state_msg.position = left_action
        self.master_arm_left_publisher.publish(joint_state_msg)

        joint_state_msg.position = right_action
        self.master_arm_right_publisher.publish(joint_state_msg)



def get_action(master_bot_left, master_bot_right):
    action = np.zeros(14)  # 6 joint + 1 gripper, for two arms
    # Arm actions
    action[:6] = master_bot_left.dxl.joint_states.position[:6]
    action[7 : 7 + 6] = master_bot_right.dxl.joint_states.position[:6]
    # Gripper actions
    action[6] = constants.MASTER_GRIPPER_JOINT_NORMALIZE_FN(master_bot_left.dxl.joint_states.position[6])
    action[7 + 6] = constants.MASTER_GRIPPER_JOINT_NORMALIZE_FN(master_bot_right.dxl.joint_states.position[6])

    return action


def make_real_env(
    init_node, *, reset_position: Optional[List[float]] = None, setup_robots: bool = True,
    urdf_path: Optional[str] = None, gate_threshold: float = 0.01,
) -> RealEnv:
    return RealEnv(
        init_node, reset_position=reset_position, setup_robots=setup_robots,
        urdf_path=urdf_path, gate_threshold=gate_threshold,
    )
    
if __name__ == "__main__":
    x = RealEnv(True)
    t = x.get_observation()
    print(t)

