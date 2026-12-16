"""Wire format shared by the two halves of the compensated deployment path.

The compensated policy is split across two processes so that the VLA-side
process does not need torch:

  * examples/aloha_real/real_env_cobot_comp.py runs inside the lightweight
    deployment venv (examples/aloha_real/.venv). Instead of driving the arms it
    publishes the policy's raw action together with the frozen SigLIP embedding
    that action was conditioned on.
  * examples/aloha_real/deploy_compensator_node.py runs in an environment that
    has torch. It consumes those messages, runs the GRU compensator, adds the
    unnormalized residual to the raw action and drives the arms.

This module is the single source of truth for the topic names and the payload
layout, so the two sides cannot drift apart. It is deliberately dependency-free
(numpy + std_msgs only) — importing it must not pull in torch, cv_bridge or the
cobot ROS interface, since each side only has one of those.

Payload layout on POLICY_OUTPUT_TOPIC (std_msgs/Float32MultiArray)::

    data = [seq, action[0..13], image_embedding[0..E-1]]
             ^   ^--------------^  ^---------------------^
             |   ACTION_DIM = 14   E may be 0, meaning the policy response
             |                     carried no embedding this step
             monotonically increasing, so the consumer can detect drops

The layout is positional rather than described by MultiArrayLayout: the
embedding length is simply whatever is left after the seq and the action, which
keeps parsing unambiguous without leaning on layout fields whose ROS semantics
(stride/data_offset) don't actually match how they'd be used here.

float32 rather than float64 because the payload is natively float32 on both
ends (Policy.infer casts the embedding with .astype(jnp.float32)), so float64
would double the ~2048-element message at 30 Hz for no added precision.
"""

from __future__ import annotations

from typing import Optional, Tuple  # noqa: UP035

import numpy as np
from std_msgs.msg import Float32MultiArray

# The VLA process publishes here; the compensator node subscribes.
POLICY_OUTPUT_TOPIC = "/compensator/policy_output"
# Episode boundary — tells the compensator node to drop its action/embedding
# history so the first steps of a new episode don't look back into the old one.
RESET_TOPIC = "/compensator/reset"
# Debug only: the unnormalized 12-dim residual the compensator applied.
CORRECTION_TOPIC = "/compensator/correction"

# Monitoring: per-control-step gate/closure state, broadcast by whichever
# correction node is running (GRU compensator or rule controller). Same topic
# for every controller variant so a monitor works unchanged across experiments.
GATE_STATE_TOPIC = "/compensator/gate_state"
# Monitoring: internal GRU gate activations (only the GRU compensator node
# publishes this; monitors record zeros when absent).
GRU_GATES_TOPIC = "/compensator/gru_gates"
# Monitoring: full GRU hidden state at each inference step (GRU compensator
# only; monitors record zeros when absent).
GRU_HIDDEN_TOPIC = "/compensator/gru_hidden"

# GATE_STATE_TOPIC payload layout (Float32MultiArray, 5 floats):
#   [0] 1.0 if either arm's planar target was clipped this step
#   [1] mean inward Y shift (meters) from nominal to final command
#   [2] cumulative clipped steps since the last episode reset
#   [3] left XY displacement before clipping (meters)
#   [4] right XY displacement before clipping (meters)
GATE_STATE_DIM = 5

# GRU_GATES_TOPIC payload layout (Float32MultiArray, 5 floats):
#   [0] z1_mean  update-gate mean, past frame
#   [1] z2_mean  update-gate mean, current frame
#   [2] r1_mean  reset-gate mean, past frame
#   [3] r2_mean  reset-gate mean, current frame
#   [4] h_norm   L2 norm of the final hidden state
GRU_GATES_DIM = 5

# GRU_HIDDEN_TOPIC payload: the full final hidden state (gru_hidden_size floats).
# Default gru_hidden_size is 512 (see CompensatorConfig.gru_hidden_size); keep
# this in sync with the trained model.
GRU_HIDDEN_DIM = 512

# Bimanual: 7 dims per arm (6 joints + 1 gripper).
ACTION_DIM = 14

# seq wraps here. float32 only holds integers exactly up to 2^24, and at 30 Hz a
# free-running counter would reach that in ~6.5 days. Wrapping well below it keeps
# every transmitted seq exact. Consumers compare against (last + 1) % SEQ_MODULUS.
SEQ_MODULUS = 1_000_000

# Index of the seq element, then where the action starts/ends.
_SEQ_INDEX = 0
_ACTION_START = 1
_ACTION_END = _ACTION_START + ACTION_DIM


def pack(seq: int, action: np.ndarray, image_embedding: Optional[np.ndarray]) -> Float32MultiArray:
    """Build the policy-output message. `image_embedding` may be None."""
    action = np.asarray(action, dtype=np.float32).reshape(-1)
    if action.size != ACTION_DIM:
        raise ValueError(f"Expected a {ACTION_DIM}-dim action, got shape {action.shape}")

    if image_embedding is None:
        embedding = np.zeros(0, dtype=np.float32)
    else:
        embedding = np.asarray(image_embedding, dtype=np.float32).reshape(-1)

    msg = Float32MultiArray()
    msg.data = np.concatenate(
        [np.array([seq], dtype=np.float32), action, embedding]
    ).tolist()
    return msg


def unpack(msg: Float32MultiArray) -> Tuple[int, np.ndarray, Optional[np.ndarray]]:  # noqa: UP006
    """Inverse of `pack`. Returns (seq, action_14d, image_embedding_or_None)."""
    data = np.asarray(msg.data, dtype=np.float32)
    if data.size < _ACTION_END:
        raise ValueError(
            f"Malformed policy-output message: got {data.size} elements, "
            f"need at least {_ACTION_END} (seq + {ACTION_DIM}-dim action)"
        )

    seq = int(data[_SEQ_INDEX])
    action = data[_ACTION_START:_ACTION_END]
    embedding = data[_ACTION_END:]
    return seq, action, embedding if embedding.size > 0 else None
