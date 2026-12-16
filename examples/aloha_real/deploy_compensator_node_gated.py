"""ROS node: learned compensator (GRU / Transformer / MLP) + XY-displacement gate.

Same input/output contract as deploy_compensator_node.py, plus an online
gate that limits the planar (x-y) end-effector displacement between the
action's target EE position and the robot's current EE position (from live
qpos).

Gate logic:
  1. Read the robot's *measured* joint state (hardware feedback) from the
     joint-state topics (default /puppet/joint_left and /puppet/joint_right,
     the convention used by the cobot/Piper driver).
  2. FK(qpos_12d) → current EE xy (left & right).
  3. FK(action_12d) → target EE xy (left & right).
  4. displacement = ||target_xy - current_xy||_2  (per arm)
  5. If displacement > threshold:
       scale the (dx, dy) vector down to norm == threshold (direction
       preserved), recompute target EE xy, solve IK from the action's
       joint angles to the clipped target, replace action_12d with IK result.
  6. Verify both final XY distances before publishing the 14-dim command.

The shared planar gate runs after the controller correction on every command.

Usage:
    python -m examples.aloha_real.deploy_compensator_node_gated \\
        --compensator_dir /path/to/compensator_long/10000 \\
        --urdf /path/to/aloha_front_tgt.urdf \\
        --gate_threshold 0.01 --memory_mode long --past_offset 30 --device cuda

The compensator architecture is selected with --model_type {gru,transformer,mlp}
(must match the checkpoint). All architectures share the same XY-displacement
gate described above. Input-modality ablation of the GRU is auto-detected from
its config: a "no-image" model (use_image=False) runs even when the policy
message carries no image embedding, and an "image-only" model (use_action=False)
ignores the action pair. No flag is needed for the modality.
"""

from __future__ import annotations

import argparse
import collections
import logging
import pathlib
import sys
import time
from typing import Optional

import numpy as np
import rospy
import torch
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty, Float32MultiArray, Header

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
from examples.aloha_real import compensator_protocol as _protocol
from examples.aloha_real import constants
from examples.aloha_real.joint_feedback import GateRejected, JointFeedback
from examples.aloha_real.planar_gate import PlanarGate, strip_gripper

from openpi.models_pytorch import gru_compensator
from openpi.models_pytorch import mlp_compensator
from openpi.models_pytorch import transformer_compensator
from openpi.shared import normalize

JOINT_NAMES = ["joint0", "joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]

_LEFT_ARM = slice(0, 6)
_RIGHT_ARM = slice(7, 13)


def _load_model(model_type, model_path, device, monitor_gates):
    """Load the compensator and return (model, use_image, monitor_gates).

    Only the GRU exposes internal gate monitoring via forward_with_gates(); the
    Transformer and MLP baselines are full-modality and always use plain
    forward(), so gate monitoring is forced off for them.
    """
    if model_type == "gru":
        model = gru_compensator.load(str(model_path), map_location=device)
        return model, model.config.use_image, monitor_gates
    if model_type == "transformer":
        model = transformer_compensator.load(str(model_path), map_location=device)
        return model, True, False
    if model_type == "mlp":
        model = mlp_compensator.load(str(model_path), map_location=device)
        return model, True, False
    raise ValueError(f"Unknown model_type '{model_type}'; expected 'gru', 'transformer', or 'mlp'.")


# ─────────────────────────── Gated Compensator Node ───────────────────────

class GatedCompensatorNode:
    def __init__(
        self,
        compensator_dir,
        urdf_path,
        gate_threshold=0.01,
        past_offset=constants.PAST_OFFSET,
        device="cuda",
        queue_size=10,
        monitor_gates=True,
        model_type="gru",
        memory_mode="long",
        qpos_left_topic="/puppet/joint_left",
        qpos_right_topic="/puppet/joint_right",
    ):
        self._past_offset = past_offset
        self._device = device
        self._qpos_left_topic = qpos_left_topic
        self._qpos_right_topic = qpos_right_topic
        self._memory_mode = memory_mode if model_type == "gru" else None
        self._hidden_state = None

        # --- Load compensator model (type-specific) ---
        compensator_path = pathlib.Path(compensator_dir)
        model_path = compensator_path / "model.pt"
        self._model, self._use_image, self._monitor_gates = _load_model(
            model_type, model_path, device, monitor_gates
        )
        self._model.to(device).eval()
        logging.info(
            "Loaded %s compensator from %s (use_image=%s, monitor_gates=%s, memory_mode=%s)",
            model_type, model_path, self._use_image, self._monitor_gates, self._memory_mode,
        )

        norm_stats = normalize.load(str(compensator_path / "assets"))["compensator_delta"]
        self._mean = torch.tensor(norm_stats.mean, dtype=torch.float32, device=device)
        self._std = torch.tensor(norm_stats.std, dtype=torch.float32, device=device)
        logging.info("Loaded compensator_delta norm stats (%d dims)", self._mean.numel())

        self._gate = PlanarGate(urdf_path, gate_threshold)
        logging.info("Loaded Pinocchio model from %s", urdf_path)

        # --- Compensator history ---
        self._history = collections.deque(maxlen=past_offset + 1)
        self._last_seq = None
        self._embedding_dim = self._model.config.image_embedding_dim

        # --- Live qpos from puppet arm topics ---
        self._feedback = JointFeedback()

        # --- ROS publishers (drive the arms) ---
        # Commands go only to /master/joint_* (the driver subscribes to these as
        # commands in mode 1). /puppet/joint_* is read-only sensing (measured
        # state), so we never publish there.
        self._left_publisher = rospy.Publisher("/master/joint_left", JointState, queue_size=10)
        self._right_publisher = rospy.Publisher("/master/joint_right", JointState, queue_size=10)
        self._correction_publisher = rospy.Publisher(
            _protocol.CORRECTION_TOPIC, Float32MultiArray, queue_size=10
        )
        self._gate_state_publisher = rospy.Publisher(
            _protocol.GATE_STATE_TOPIC, Float32MultiArray, queue_size=10
        )
        self._gru_gates_publisher = rospy.Publisher(
            _protocol.GRU_GATES_TOPIC, Float32MultiArray, queue_size=10
        )
        self._gru_hidden_publisher = rospy.Publisher(
            _protocol.GRU_HIDDEN_TOPIC, Float32MultiArray, queue_size=10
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
        # The gate compares FK(action) against FK(*measured* qpos). In the
        # cobot/Piper setup the arm driver publishes measured joint state on
        # /puppet/joint_left|right (the same topics robot_utils_cobot.py reads).
        # ROS does not echo a node's own messages back to it, so this subscriber
        # receives the driver's measured state rather than this node's commands.
        rospy.Subscriber(self._qpos_left_topic, JointState, self._feedback.update_left, queue_size=1)
        rospy.Subscriber(self._qpos_right_topic, JointState, self._feedback.update_right, queue_size=1)
        logging.info("Listening on %s", _protocol.POLICY_OUTPUT_TOPIC)

    # ── Reset ──────────────────────────────────────────────────────────────

    def _reset_callback(self, _msg):
        self._history.clear()
        self._last_seq = None
        self._gate.event_count = 0
        self._hidden_state = None
        logging.info("Episode reset — compensator history and hidden state cleared")

    # ── Policy output callback ─────────────────────────────────────────────

    def _policy_output_callback(self, msg):
        try:
            seq, action_14d, image_embedding = _protocol.unpack(msg)
        except ValueError:
            logging.exception("Dropping malformed policy-output message")
            return

        if self._last_seq is not None:
            expected = (self._last_seq + 1) % _protocol.SEQ_MODULUS
            if seq != expected:
                logging.warning("Dropped policy-output message(s): expected seq %d, got %d", expected, seq)
        self._last_seq = seq

        try:
            self._feedback.read()
        except GateRejected as exc:
            rospy.logwarn_throttle(1.0, f"Withholding both arm commands: {exc}")
            return
        if not np.isfinite(action_14d).all() or (image_embedding is not None and not np.isfinite(image_embedding).all()):
            rospy.logwarn_throttle(1.0, "Withholding both arm commands: non-finite policy output")
            return

        correction_12d = None
        if self._use_image and image_embedding is None:
            action_pre_gate = action_14d
            gates_summary = None
            hidden_state = None
        elif self._use_image and image_embedding.size != self._embedding_dim:
            logging.error(
                "Embedding dim mismatch: model expects %d, received %d. Passing action through uncorrected.",
                self._embedding_dim, image_embedding.size,
            )
            action_pre_gate = action_14d
            gates_summary = None
            hidden_state = None
        else:
            # For the no-image ablation (use_image=False) the embedding may be
            # None; the model ignores it and reads only the action pair.
            self._history.append((action_14d, image_embedding))
            past_action_14d, past_image_embedding = self._history[0]

            correction_12d, gates_summary, hidden_state = self._infer_correction(
                action_14d, image_embedding, past_action_14d, past_image_embedding
            )

            action_pre_gate = action_14d.copy()
            action_pre_gate[_LEFT_ARM] += correction_12d[0:6]
            action_pre_gate[_RIGHT_ARM] += correction_12d[6:12]

        # Refresh feedback after inference, which can take several control periods.
        try:
            action_out, gate_diag = self._gate.apply_live(action_pre_gate, self._feedback)
        except (GateRejected, np.linalg.LinAlgError, RuntimeError, ValueError) as exc:
            rospy.logwarn_throttle(1.0, f"Withholding both arm commands: {exc}")
            return

        if correction_12d is not None:
            self._correction_publisher.publish(Float32MultiArray(data=correction_12d.tolist()))
        self._publish_monitor_state(action_14d, action_out, gate_diag, gates_summary, hidden_state)
        self._publish_action(action_out)

    def _publish_monitor_state(self, action_raw_14d, action_final_14d, gate_diag, gates_summary, hidden_state):
        """Broadcast per-step gate + closure state for the monitor script.

        closure = mean inward EE y-displacement the correction+gate induced
        relative to the raw policy action (positive = arms pulling together).
        """
        gate_state = self._gate.monitor_state(action_raw_14d, action_final_14d, gate_diag)
        self._gate_state_publisher.publish(Float32MultiArray(data=gate_state))

        if gates_summary is None:
            gates_summary = np.zeros(_protocol.GRU_GATES_DIM, dtype=np.float32)
        self._gru_gates_publisher.publish(Float32MultiArray(data=gates_summary.tolist()))

        if hidden_state is None:
            hidden_state = np.zeros(_protocol.GRU_HIDDEN_DIM, dtype=np.float32)
        self._gru_hidden_publisher.publish(Float32MultiArray(data=hidden_state.tolist()))

    # ── Compensator inference ──────────────────────────────────────────────

    def _to_embedding(self, image_embedding):
        """Return a (1, embedding_dim) tensor; None -> zeros (used by the
        no-image ablation, whose model never reads the embedding)."""
        if image_embedding is None:
            return torch.zeros(1, self._embedding_dim, device=self._device)
        return torch.from_numpy(image_embedding).float().unsqueeze(0).to(self._device)

    def _infer_correction(self, cur_action_14d, cur_image_embedding,
                          past_action_14d, past_image_embedding):
        with torch.no_grad():
            cur_action = torch.from_numpy(strip_gripper(cur_action_14d)).float().unsqueeze(0).to(self._device)
            past_action = torch.from_numpy(strip_gripper(past_action_14d)).float().unsqueeze(0).to(self._device)
            cur_emb = self._to_embedding(cur_image_embedding)
            past_emb = self._to_embedding(past_image_embedding)

            long_memory = self._memory_mode == "long"
            gates_summary = None
            hidden_state = None
            if long_memory:
                # Long-memory: one GRU step per tick; the hidden state persists
                # across the episode (matches trajectory training). The pair-based
                # gate summary (past/current split) does not apply here, so only
                # the persistent hidden state is published.
                normalized_pred, hidden = self._model.forward_step(
                    cur_action, cur_emb, past_action, self._hidden_state
                )
                self._hidden_state = hidden
                hidden_state = hidden[0, 0].cpu().numpy().astype(np.float32)
            elif self._monitor_gates:
                normalized_pred, gates, hidden = self._model.forward_with_gates(
                    cur_action, cur_emb, past_action, past_emb
                )
                gates_summary = np.array([
                    gates["z"][0, 0].mean().item(),   # update gate, past frame
                    gates["z"][0, 1].mean().item(),   # update gate, current frame
                    gates["r"][0, 0].mean().item(),   # reset gate, past frame
                    gates["r"][0, 1].mean().item(),   # reset gate, current frame
                    hidden[0].norm().item(),          # final hidden-state norm
                ], dtype=np.float32)
                hidden_state = hidden[0].cpu().numpy().astype(np.float32)
            else:
                normalized_pred = self._model(cur_action, cur_emb, past_action, past_emb)

            correction = (normalized_pred[0] * (self._std + 1e-6) + self._mean).cpu().numpy()
            return correction, gates_summary, hidden_state

    # ── Publish to arms ────────────────────────────────────────────────────

    def _publish_action(self, action_14d):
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
        "--compensator_dir", required=True,
        help="Checkpoint dir from the training script (model.pt + assets/).",
    )
    parser.add_argument(
        "--urdf", required=True,
        help="Path to ALOHA URDF for Pinocchio FK/IK.",
    )
    parser.add_argument(
        "--gate_threshold", type=float, default=0.01,
        help="Max allowed ||action_xy - qpos_xy|| planar displacement per step (meters).",
    )
    parser.add_argument(
        "--past_offset", type=int, default=constants.PAST_OFFSET,
        help="Steps back for the compensator's 'past' frame.",
    )
    parser.add_argument(
        "--device", default="cuda", help="PyTorch inference device (default cuda). Use cpu for CPU inference."
    )
    parser.add_argument(
        "--model_type", choices=["gru", "transformer", "mlp"], default="gru",
        help="Compensator architecture to load (must match the checkpoint).",
    )
    parser.add_argument(
        "--memory_mode", choices=["short", "long"], default="long",
        help="GRU memory mode: 'short' resets h_0=0 every inference; "
             "'long' persists the hidden state across steps until reset.",
    )
    parser.add_argument(
        "--qpos_left_topic", default="/puppet/joint_left",
        help="ROS topic carrying the *measured* left-arm joint state (hardware feedback).",
    )
    parser.add_argument(
        "--qpos_right_topic", default="/puppet/joint_right",
        help="ROS topic carrying the *measured* right-arm joint state (hardware feedback).",
    )
    parser.add_argument(
        "--no_monitor_gates", action="store_true",
        help="Disable GRU gate monitoring (uses the fused GRU kernel instead of "
             "the manually unrolled pass). Gate-state/GRU-gate topics are still published.",
    )
    args, _ = parser.parse_known_args()

    rospy.init_node("gated_compensator_node", anonymous=True)
    GatedCompensatorNode(
        compensator_dir=args.compensator_dir,
        urdf_path=args.urdf,
        gate_threshold=args.gate_threshold,
        past_offset=args.past_offset,
        device=args.device,
        monitor_gates=not args.no_monitor_gates,
        model_type=args.model_type,
        memory_mode=args.memory_mode,
        qpos_left_topic=args.qpos_left_topic,
        qpos_right_topic=args.qpos_right_topic,
    )
    rospy.spin()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
