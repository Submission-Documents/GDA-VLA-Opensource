"""ROS node: rule-based (non-learned) closure controllers — rotate/lift task.

Sibling of deploy_rule_controller_node.py (grasp task). Same wire contract —
subscribes to the VLA client's raw actions on /compensator/policy_output and
drives the arms on /master|puppet/joint_* — and the same two controller
modes, but the region-detection heuristic mirrors get_upward_regions from
scripts/tools/trans_data_phproxy_torque_origact_trialtorque_fvis_rotate_compensate_dn1cm_deeper.py
instead of get_backward_regions:

  grasp task  : EE x (dim 0) monotonically DECREASING, window MIN at rightmost
  rotate task : EE z (dim 2) monotonically INCREASING, window MAX at rightmost

adaptive — lift-event-driven closure.
    A sliding window over the dim-2 (z) component of both end-effector
    positions (FK of live qpos from /puppet/joint_left|right) is maintained:
      * both arms' dim-2 monotonically increasing over the window
        (strict increase, same as get_upward_regions: z[t] > z[t-1])
        -> an upward/lift region is in progress; apply the current closure delta
      * the increase ends — the window MAXIMUM of dim-2 is no longer at the
        rightmost sample -> this lift region is over; increase the closure
        delta for subsequent regions (delta += --closure_step, capped at
        --closure_max).
    Closure is applied exactly like the offline data conversion: FK the
    action to EE space, shift left y by -delta / right y by +delta, then IK
    back to joint space and replace the arm dims of the 14-dim action.

naive — time-driven closure (no event awareness at all).
    delta ramps linearly from 0 to --ramp_max over --ramp_time seconds
    after each episode reset and is applied to every action, whether or not
    a lift region is active.

The shared planar gate runs after the controller correction on every command.

Usage:
    # Rule controller A: lift-detection adaptive closure
    python -m examples.aloha_real.deploy_rule_controller_rotate_node \
        --mode adaptive \
        --urdf Robot_Assets/aloha_new_description/urdf/aloha_front_tgt.urdf \
        --window_size 15 --closure_step 0.003 --closure_max 0.01

    # Rule controller B: naive time ramp to 0.01 over 30 s
    python -m examples.aloha_real.deploy_rule_controller_rotate_node \
        --mode naive \
        --urdf Robot_Assets/aloha_new_description/urdf/aloha_front_tgt.urdf \
        --ramp_time 30.0 --ramp_max 0.01
"""

from __future__ import annotations

import argparse
import collections
import logging
import time

import numpy as np
import rospy
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty, Float32MultiArray, Header

from examples.aloha_real import compensator_protocol as _protocol
from examples.aloha_real.joint_feedback import GateRejected, JointFeedback
from examples.aloha_real.planar_gate import PlanarGate, strip_gripper

# Matches real_env_cobot.RealEnv.move_arm — this node takes over those topics.
JOINT_NAMES = ["joint0", "joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]

# ─────────────────────────── Rule controllers ─────────────────────────────

class AdaptiveLiftController:
    """Lift-event-driven closure (controller A, rotate/lift task).

    Mirrors get_upward_regions from the offline rotate data-conversion script:
    an upward (lifting) region is in progress while the dim-2 (z) component of
    BOTH end-effector positions increases monotonically over a sliding window
    (strict increase, z[t] > z[t-1], same as the offline heuristic); the region
    is over once the window MAXIMUM of dim-2 is no longer the rightmost sample.
    Each completed lift region raises the closure delta applied during
    subsequent regions.
    """

    def __init__(self, window_size=15, mono_tol=0.0, min_rise=0.002,
                 closure_init=0.0, closure_step=0.003, closure_max=0.01):
        self._window_size = window_size
        self._mono_tol = mono_tol
        self._min_rise = min_rise
        self._step = closure_step
        self._max = closure_max
        self._init = closure_init
        self._fl_z = collections.deque(maxlen=window_size)
        self._fr_z = collections.deque(maxlen=window_size)
        self._lift_active = False
        self.closure = closure_init
        self.event_count = 0  # cumulative closure-increase events (completed lift regions)

    def reset(self):
        self._fl_z.clear()
        self._fr_z.clear()
        self._lift_active = False
        self.closure = self._init
        self.event_count = 0

    def gate_active(self):
        return self._lift_active

    def _increasing(self, w):
        """Monotonic increase over the window, same strict rule as
        get_upward_regions (z[t] > z[t-1]); mono_tol relaxes it to
        z[t] > z[t-1] - tol if set. min_rise is an anti-noise guard so a
        stationary arm cannot fake a lift region."""
        d = np.diff(w)
        return bool(np.all(d > -self._mono_tol)) and (w[-1] - w[0]) > self._min_rise

    def step(self, fl_z, fr_z):
        """Observe the newest dim-2 EE positions; return the closure delta to
        apply to the action this step (0.0 = pass the action through)."""
        if fl_z is None or fr_z is None:
            return 0.0  # no live qpos yet — cannot detect, don't correct

        self._fl_z.append(fl_z)
        self._fr_z.append(fr_z)
        if len(self._fl_z) < self._window_size:
            return 0.0  # window not full yet

        fl_w = np.asarray(self._fl_z)
        fr_w = np.asarray(self._fr_z)

        if self._lift_active:
            # Lift region ends when the dim-2 MAXIMUM is no longer at the
            # rightmost sample of the window (increase stalled or reversed).
            ended = (np.argmax(fl_w) != self._window_size - 1) or \
                    (np.argmax(fr_w) != self._window_size - 1)
            if ended:
                self._lift_active = False
                self.closure = min(self.closure + self._step, self._max)
                self.event_count += 1
                logging.info("Lift region ended (event #%d) — closure increased to %.4f m",
                             self.event_count, self.closure)
        else:
            if self._increasing(fl_w) and self._increasing(fr_w):
                self._lift_active = True
                logging.info("Lift region detected — applying closure %.4f m", self.closure)

        return self.closure if self._lift_active else 0.0


class NaiveRampController:
    """Time-driven closure (controller B): no event awareness whatsoever.

    The closure delta ramps linearly from 0 to ramp_max over ramp_time seconds
    after each episode reset and is applied to every action.
    """

    def __init__(self, ramp_time=30.0, ramp_max=0.01):
        self._ramp_time = ramp_time
        self._ramp_max = ramp_max
        self._t0 = None
        self.closure = 0.0
        self.event_count = 0  # naive controller has no discrete events

    def reset(self):
        self._t0 = None
        self.closure = 0.0

    def gate_active(self):
        return self.closure > 0.0

    def step(self, fl_z, fr_z):
        del fl_z, fr_z  # naive: ignores robot state entirely
        if self._t0 is None:
            self._t0 = time.monotonic()  # "work" starts at the first action
        elapsed = time.monotonic() - self._t0
        self.closure = min(elapsed / self._ramp_time, 1.0) * self._ramp_max
        return self.closure


# ─────────────────────────── ROS node ─────────────────────────────────────

class RuleControllerRotateNode:
    def __init__(self, mode, urdf_path, controller, queue_size=10, gate_threshold=0.01):
        self._mode = mode
        self._controller = controller

        self._gate = PlanarGate(urdf_path, gate_threshold)
        logging.info("Loaded Pinocchio model from %s", urdf_path)

        # --- Live qpos from puppet arm topics ---
        self._feedback = JointFeedback()

        self._last_seq = None

        # --- ROS publishers (drive the arms) ---
        self._left_publisher = rospy.Publisher("/master/joint_left", JointState, queue_size=10)
        self._right_publisher = rospy.Publisher("/master/joint_right", JointState, queue_size=10)
        self._correction_publisher = rospy.Publisher(
            _protocol.CORRECTION_TOPIC, Float32MultiArray, queue_size=10
        )
        self._gate_state_publisher = rospy.Publisher(
            _protocol.GATE_STATE_TOPIC, Float32MultiArray, queue_size=10
        )

        # --- ROS subscribers ---
        rospy.Subscriber(_protocol.RESET_TOPIC, Empty, self._reset_callback, queue_size=1)
        rospy.Subscriber(
            _protocol.POLICY_OUTPUT_TOPIC,
            Float32MultiArray,
            self._policy_output_callback,
            queue_size=queue_size,
            tcp_nodelay=True,
        )
        rospy.Subscriber("/puppet/joint_left", JointState, self._feedback.update_left, queue_size=1)
        rospy.Subscriber("/puppet/joint_right", JointState, self._feedback.update_right, queue_size=1)
        logging.info("Rule controller (rotate, %s) listening on %s", mode, _protocol.POLICY_OUTPUT_TOPIC)

    # ── Reset ──────────────────────────────────────────────────────────────

    def _reset_callback(self, _msg):
        self._controller.reset()
        self._gate.event_count = 0
        self._last_seq = None
        logging.info("Episode reset — rule controller (rotate, %s) state cleared", self._mode)

    # ── Policy output callback ─────────────────────────────────────────────

    def _policy_output_callback(self, msg):
        try:
            seq, action_14d, _image_embedding = _protocol.unpack(msg)
        except ValueError:
            logging.exception("Dropping malformed policy-output message")
            return
        # The rule controllers never use the SigLIP embedding; it is unpacked
        # only to validate the message.

        if self._last_seq is not None:
            expected = (self._last_seq + 1) % _protocol.SEQ_MODULUS
            if seq != expected:
                logging.warning("Dropped policy-output message(s): expected seq %d, got %d", expected, seq)
        self._last_seq = seq

        try:
            if not np.isfinite(action_14d).all():
                raise GateRejected("non-finite policy output")
            cur_fl, cur_fr = self._gate.positions(self._feedback.read())
            delta = self._controller.step(cur_fl[2], cur_fr[2])
            action_pre_gate = self._gate.apply_closure(action_14d, delta)
            action_out, diag = self._gate.apply_live(action_pre_gate, self._feedback)
            gate_state = self._gate.monitor_state(action_14d, action_out, diag)
        except (GateRejected, np.linalg.LinAlgError, RuntimeError, ValueError) as exc:
            rospy.logwarn_throttle(1.0, f"Withholding both arm commands: {exc}")
            return

        correction_12d = strip_gripper(action_pre_gate) - strip_gripper(action_14d)
        self._gate_state_publisher.publish(Float32MultiArray(data=gate_state))
        self._correction_publisher.publish(Float32MultiArray(data=correction_12d.tolist()))
        self._publish_action(action_out)

    # ── Publish to arms ────────────────────────────────────────────────────

    def _publish_action(self, action_14d):
        """Drive both arms, mirroring real_env_cobot.RealEnv.move_arm."""
        action = np.asarray(action_14d, dtype=np.float64).tolist()
        state_len = len(action) // 2
        left_action = action[:state_len]
        right_action = action[state_len:]

        joint_state_msg = JointState()
        joint_state_msg.header = Header()
        joint_state_msg.name = JOINT_NAMES
        joint_state_msg.header.stamp = rospy.Time.now()

        joint_state_msg.position = left_action
        self._left_publisher.publish(joint_state_msg)

        joint_state_msg.position = right_action
        self._right_publisher.publish(joint_state_msg)


# ─────────────────────────── Entry point ──────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", required=True, choices=["adaptive", "naive"],
        help="adaptive: lift-detection-driven closure; naive: time-ramp closure.",
    )
    parser.add_argument(
        "--urdf", required=True,
        help="Path to ALOHA URDF for Pinocchio FK/IK.",
    )
    parser.add_argument(
        "--gate_threshold", type=float, default=0.01,
        help="Per-arm XY displacement limit in meters after scripted closure.",
    )
    # adaptive-mode parameters
    parser.add_argument(
        "--window_size", type=int, default=15,
        help="Sliding-window length (steps) for lift-region detection on EE dim-2 (z).",
    )
    parser.add_argument(
        "--mono_tol", type=float, default=0.0,
        help="Monotonic-increase tolerance (m); get_upward_regions is strict (0.0).",
    )
    parser.add_argument(
        "--min_rise", type=float, default=0.002,
        help="Minimum total dim-2 rise across the window (m) to count as a lift "
             "region (anti-noise guard; set 0 for the pure heuristic).",
    )
    parser.add_argument(
        "--closure_init", type=float, default=0.0,
        help="Closure delta (m) applied during the first lift region of an episode.",
    )
    parser.add_argument(
        "--closure_step", type=float, default=0.003,
        help="Closure increment (m) after each completed lift region.",
    )
    parser.add_argument(
        "--closure_max", type=float, default=0.01,
        help="Upper bound on the closure delta (m).",
    )
    # naive-mode parameters
    parser.add_argument(
        "--ramp_time", type=float, default=30.0,
        help="Seconds after episode start for the naive closure to reach ramp_max.",
    )
    parser.add_argument(
        "--ramp_max", type=float, default=0.01,
        help="Naive controller's final closure delta (m).",
    )
    args, _ = parser.parse_known_args()

    if args.mode == "adaptive":
        controller = AdaptiveLiftController(
            window_size=args.window_size,
            mono_tol=args.mono_tol,
            min_rise=args.min_rise,
            closure_init=args.closure_init,
            closure_step=args.closure_step,
            closure_max=args.closure_max,
        )
    else:
        controller = NaiveRampController(
            ramp_time=args.ramp_time,
            ramp_max=args.ramp_max,
        )

    rospy.init_node("rule_controller_rotate_node", anonymous=True)
    RuleControllerRotateNode(mode=args.mode, urdf_path=args.urdf, controller=controller, gate_threshold=args.gate_threshold)
    rospy.spin()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
