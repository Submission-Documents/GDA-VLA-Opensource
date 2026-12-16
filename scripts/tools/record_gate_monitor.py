#!/usr/bin/env python3
# -- coding: UTF-8
"""Standalone ROS monitor for compensated / rule-controlled deployments.

Records, fully asynchronously and with zero blocking on topic sync:

  * control stream at the nominal command rate (default 30 Hz):
      - puppet joint states (qpos / qvel / effort, 14-dim)
      - commanded actions (master topics, 14-dim)
      - gate/closure state   (/compensator/gate_state, 5-dim)
      - GRU gate activations (/compensator/gru_gates, 5-dim; zeros when the
        running controller is not the GRU compensator)
      - GRU full hidden state (/compensator/gru_hidden, gru_hidden_size-dim;
        zeros when the running controller is not the GRU compensator)
      - applied correction   (/compensator/correction, 12-dim)
  * camera images at a default 30 Hz (independent stream, own timestamps).

The monitor can be started at any time, independently of the rest of the
deployment: it begins recording immediately after launch, and any topic that
has not (yet) been published is recorded as zeros. The number of control
timesteps is given by --max_timesteps.

Works unchanged across controllers because every correction node publishes
the same gate-state layout (see examples/aloha_real/compensator_protocol.py):
the GRU gated node, the rule-based adaptive controller and the naive ramp
controller all broadcast on /compensator/gate_state.

Usage:
    python scripts/tools/record_gate_monitor.py \
        --dataset_dir ~/monitor_data --task_name box_grasp \
        --episode_idx 0 --max_timesteps 600

    # 600 samples at 30 Hz cover about 20 s of control data and 600 image frames.
"""

import argparse
import os
import pathlib
import sys
import time

import numpy as np

import h5py
import rospy
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float32MultiArray
from cv_bridge import CvBridge

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from examples.aloha_real import compensator_protocol as _protocol
from examples.aloha_real import constants

ACTION_DIM = 14
CORRECTION_DIM = 12
IMG_HEIGHT = 480
IMG_WIDTH = 640


class GateMonitor:
    def __init__(self, args):
        self.args = args
        self._bridge = CvBridge()

        # Latest-message slots; None until the first message arrives.
        self._puppet_left = None
        self._puppet_right = None
        self._master_left = None
        self._master_right = None
        self._gate_state = None
        self._gru_gates = None
        self._gru_hidden = None
        self._correction = None
        self._images = {}  # cam_name -> latest Image msg

        self._ctrl_records = []
        self._img_records = []

        self._init_ros()

    # ── ROS setup ──────────────────────────────────────────────────────────

    def _init_ros(self):
        rospy.init_node('gate_monitor', anonymous=True)

        rospy.Subscriber(self.args.puppet_arm_left_topic, JointState,
                         lambda m: setattr(self, '_puppet_left', m), queue_size=100, tcp_nodelay=True)
        rospy.Subscriber(self.args.puppet_arm_right_topic, JointState,
                         lambda m: setattr(self, '_puppet_right', m), queue_size=100, tcp_nodelay=True)
        rospy.Subscriber(self.args.master_arm_left_topic, JointState,
                         lambda m: setattr(self, '_master_left', m), queue_size=100, tcp_nodelay=True)
        rospy.Subscriber(self.args.master_arm_right_topic, JointState,
                         lambda m: setattr(self, '_master_right', m), queue_size=100, tcp_nodelay=True)

        rospy.Subscriber(_protocol.GATE_STATE_TOPIC, Float32MultiArray,
                         lambda m: setattr(self, '_gate_state', m), queue_size=100, tcp_nodelay=True)
        rospy.Subscriber(_protocol.GRU_GATES_TOPIC, Float32MultiArray,
                         lambda m: setattr(self, '_gru_gates', m), queue_size=100, tcp_nodelay=True)
        rospy.Subscriber(_protocol.GRU_HIDDEN_TOPIC, Float32MultiArray,
                         lambda m: setattr(self, '_gru_hidden', m), queue_size=100, tcp_nodelay=True)
        rospy.Subscriber(_protocol.CORRECTION_TOPIC, Float32MultiArray,
                         lambda m: setattr(self, '_correction', m), queue_size=100, tcp_nodelay=True)

        cam_topics = [self.args.img_front_topic, self.args.img_left_topic, self.args.img_right_topic]
        for cam_name, topic in zip(self.args.camera_names, cam_topics):
            self._images[cam_name] = None
            rospy.Subscriber(topic, Image, self._make_img_cb(cam_name),
                             queue_size=100, tcp_nodelay=True)

    def _make_img_cb(self, cam_name):
        def cb(msg):
            self._images[cam_name] = msg
        return cb

    # ── Snapshot helpers (never block; missing topics -> zeros) ────────────

    @staticmethod
    def _joint_field(msg, attr, n=ACTION_DIM // 2):
        if msg is None:
            return np.zeros(n)
        v = np.asarray(getattr(msg, attr), dtype=np.float64)
        if v.size < n:
            v = np.pad(v, (0, n - v.size))
        return v[:n]

    @staticmethod
    def _float_array(msg, dim):
        if msg is None:
            return np.zeros(dim)
        v = np.asarray(msg.data, dtype=np.float32)
        if v.size < dim:
            v = np.pad(v, (0, dim - v.size))
        return v[:dim]

    def _snapshot_control(self, t_now):
        return {
            't': t_now,
            'qpos': np.concatenate([self._joint_field(self._puppet_left, 'position'),
                                    self._joint_field(self._puppet_right, 'position')]),
            'qvel': np.concatenate([self._joint_field(self._puppet_left, 'velocity'),
                                    self._joint_field(self._puppet_right, 'velocity')]),
            'effort': np.concatenate([self._joint_field(self._puppet_left, 'effort'),
                                      self._joint_field(self._puppet_right, 'effort')]),
            'action': np.concatenate([self._joint_field(self._master_left, 'position'),
                                      self._joint_field(self._master_right, 'position')]),
            'correction': self._float_array(self._correction, CORRECTION_DIM),
            'gate_state': self._float_array(self._gate_state, _protocol.GATE_STATE_DIM),
            'gru_gates': self._float_array(self._gru_gates, _protocol.GRU_GATES_DIM),
            'gru_hidden': self._float_array(self._gru_hidden, _protocol.GRU_HIDDEN_DIM),
        }

    def _snapshot_images(self, t_now):
        frames = {}
        for cam_name in self.args.camera_names:
            msg = self._images.get(cam_name)
            if msg is None:
                frames[cam_name] = np.zeros((IMG_HEIGHT, IMG_WIDTH, 3), dtype=np.uint8)
            else:
                frames[cam_name] = self._bridge.imgmsg_to_cv2(msg, 'passthrough')
        return {'t': t_now, 'frames': frames}

    # ── Main recording loop ────────────────────────────────────────────────

    def process(self):
        ctrl_dt = 1.0 / self.args.control_rate
        img_dt = 1.0 / self.args.image_rate
        next_ctrl = time.time()
        next_img = next_ctrl

        print(f"\033[32mMonitor started — recording immediately. "
              f"Control @ {self.args.control_rate} Hz x {self.args.max_timesteps} steps, "
              f"images @ {self.args.image_rate} Hz. Topics not yet published are recorded as 0.\033[0m")

        while len(self._ctrl_records) < self.args.max_timesteps and not rospy.is_shutdown():
            now = time.time()
            if now >= next_ctrl:
                self._ctrl_records.append(self._snapshot_control(now))
                next_ctrl += ctrl_dt
                if len(self._ctrl_records) % 100 == 0:
                    print("Control steps: ", len(self._ctrl_records))
            if now >= next_img:
                self._img_records.append(self._snapshot_images(now))
                next_img += img_dt
            time.sleep(0.0005)

        print("len(control records): ", len(self._ctrl_records))
        print("len(image records)  : ", len(self._img_records))
        return self._ctrl_records, self._img_records

    # ── Save ───────────────────────────────────────────────────────────────

    def save(self, dataset_path):
        ctrl, imgs = self._ctrl_records, self._img_records
        n, m = len(ctrl), len(imgs)

        t0 = time.time()
        with h5py.File(dataset_path + '.hdf5', 'w', rdcc_nbytes=1024**2 * 2) as root:
            root.attrs['sim'] = False
            root.attrs['compress'] = False
            root.attrs['control_rate'] = self.args.control_rate
            root.attrs['image_rate'] = self.args.image_rate
            root.attrs['gate_state_layout'] = 'xy_clipped, closure_m, clipped_step_count, left_xy_before_m, right_xy_before_m'
            root.attrs['gru_gates_layout'] = 'z1_mean, z2_mean, r1_mean, r2_mean, h_norm'
            root.attrs['gru_hidden_layout'] = f'full GRU hidden state, {_protocol.GRU_HIDDEN_DIM} dims'

            obs = root.create_group('observations')
            _ = obs.create_dataset('qpos', (n, ACTION_DIM))
            _ = obs.create_dataset('qvel', (n, ACTION_DIM))
            _ = obs.create_dataset('effort', (n, ACTION_DIM))
            _ = root.create_dataset('action', (n, ACTION_DIM))

            comp = root.create_group('compensator')
            _ = comp.create_dataset('correction', (n, CORRECTION_DIM))
            _ = comp.create_dataset('gate_state', (n, _protocol.GATE_STATE_DIM))
            _ = comp.create_dataset('gru_gates', (n, _protocol.GRU_GATES_DIM))
            _ = comp.create_dataset('gru_hidden', (n, _protocol.GRU_HIDDEN_DIM))

            ts = root.create_group('timestamps')
            # Epoch timestamps need double precision to distinguish adjacent samples.
            _ = ts.create_dataset('control', (n,), dtype='float64')
            _ = ts.create_dataset('images', (m,), dtype='float64')

            image = obs.create_group('images')
            for cam_name in self.args.camera_names:
                _ = image.create_dataset(cam_name, (m, IMG_HEIGHT, IMG_WIDTH, 3), dtype='uint8',
                                         chunks=(1, IMG_HEIGHT, IMG_WIDTH, 3))

            for i, rec in enumerate(ctrl):
                obs['qpos'][i] = rec['qpos']
                obs['qvel'][i] = rec['qvel']
                obs['effort'][i] = rec['effort']
                root['action'][i] = rec['action']
                comp['correction'][i] = rec['correction']
                comp['gate_state'][i] = rec['gate_state']
                comp['gru_gates'][i] = rec['gru_gates']
                comp['gru_hidden'][i] = rec['gru_hidden']
                ts['control'][i] = rec['t']

            for i, rec in enumerate(imgs):
                ts['images'][i] = rec['t']
                for cam_name in self.args.camera_names:
                    image[cam_name][i] = rec['frames'][cam_name]

        print(f'\033[32m\nSaving: {time.time() - t0:.1f} secs. %s \033[0m\n' % dataset_path)


def get_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_dir', action='store', type=str, help='Dataset dir.',
                        default='./monitor_data', required=False)
    parser.add_argument('--task_name', action='store', type=str, help='Task name.',
                        default='box_grasp_monitor', required=False)
    parser.add_argument('--episode_idx', action='store', type=int, help='Episode index.',
                        default=0, required=False)

    parser.add_argument('--max_timesteps', action='store', type=int,
                        help='Number of control-rate timesteps to record.', default=600, required=False)
    parser.add_argument('--control_rate', action='store', type=int,
                        help='Control-stream sampling rate in Hz.',
                        default=constants.CONTROL_HZ, required=False)
    parser.add_argument('--image_rate', action='store', type=int,
                        help='Image sampling rate (Hz).', default=constants.CONTROL_HZ, required=False)

    parser.add_argument('--camera_names', action='store', type=str, nargs='+', help='camera_names',
                        default=['cam_high'], required=False)
    # topic name of color image (front / left / right, matched to camera_names in order)
    parser.add_argument('--img_front_topic', action='store', type=str, help='img_front_topic',
                        default='/camera_f/color/image_raw', required=False)
    parser.add_argument('--img_left_topic', action='store', type=str, help='img_left_topic',
                        default='/camera_l/color/image_raw', required=False)
    parser.add_argument('--img_right_topic', action='store', type=str, help='img_right_topic',
                        default='/camera_r/color/image_raw', required=False)

    # topic name of arm
    parser.add_argument('--master_arm_left_topic', action='store', type=str, help='master_arm_left_topic',
                        default='/master/joint_left', required=False)
    parser.add_argument('--master_arm_right_topic', action='store', type=str, help='master_arm_right_topic',
                        default='/master/joint_right', required=False)
    parser.add_argument('--puppet_arm_left_topic', action='store', type=str, help='puppet_arm_left_topic',
                        default='/puppet/joint_left', required=False)
    parser.add_argument('--puppet_arm_right_topic', action='store', type=str, help='puppet_arm_right_topic',
                        default='/puppet/joint_right', required=False)

    args = parser.parse_args()
    return args


def main():
    args = get_arguments()
    monitor = GateMonitor(args)
    monitor.process()

    dataset_dir = os.path.join(args.dataset_dir, args.task_name)
    if not os.path.exists(dataset_dir):
        os.makedirs(dataset_dir)
    dataset_path = os.path.join(dataset_dir, "episode_" + str(args.episode_idx))
    monitor.save(dataset_path)


if __name__ == '__main__':
    main()

# python scripts/tools/record_gate_monitor.py --dataset_dir ~/monitor_data --max_timesteps 600 --episode_idx 0
