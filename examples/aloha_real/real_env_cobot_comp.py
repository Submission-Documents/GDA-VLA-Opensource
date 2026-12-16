# Ignore lint errors because this file mirrors real_env_cobot.py, which is mostly
# copied from ACT (https://github.com/tonyzhaozh/act).
# ruff: noqa
"""Cobot env for the *compensated* deployment path.

Behaves exactly like examples/aloha_real/real_env_cobot.py — same cameras, same
joint-state observations, same penetration subscriber — except for what it does
with an action. Where RealEnv publishes joint commands straight to
/master/joint_* and /puppet/joint_*, this env publishes the policy's raw action
plus the SigLIP embedding it was conditioned on to the compensator topics (see
examples/aloha_real/compensator_protocol.py).

examples/aloha_real/deploy_compensator_node.py, running in a separate process
that has torch, then applies the GRU compensator's residual and is the one that
actually drives the arms. That split is what lets this process — and therefore
the whole VLA client — run in the lightweight examples/aloha_real/.venv without
torch or the openpi training stack installed.

Subclasses RealEnv rather than copying it so the observation pipeline stays in
lockstep with the uncompensated path.
"""

from __future__ import annotations

import time
from typing import List, Optional  # noqa: UP035

import dm_env
import numpy as np
import rospy
from std_msgs.msg import Empty, Float32MultiArray

from examples.aloha_real import compensator_protocol as _protocol
from examples.aloha_real import constants
from examples.aloha_real.real_env_cobot import RealEnv


class RealEnvComp(RealEnv):
    """RealEnv that hands actions to the compensator node instead of the arms.

    Action space and observation space are identical to RealEnv; only the
    downstream consumer of `step()` changes.
    """

    def __init__(
        self,
        init_node,
        *,
        reset_position: Optional[List[float]] = None,
        setup_robots: bool = True,
        wait_for_compensator: float = 10.0,
    ):
        super().__init__(init_node, reset_position=reset_position, setup_robots=setup_robots)

        self._policy_output_publisher = rospy.Publisher(
            _protocol.POLICY_OUTPUT_TOPIC, Float32MultiArray, queue_size=10
        )
        self._reset_publisher = rospy.Publisher(_protocol.RESET_TOPIC, Empty, queue_size=1)
        self._seq = 0
        self._warned_missing_embedding = False

        self._wait_for_compensator(timeout=wait_for_compensator)

    def _wait_for_compensator(self, timeout: float = 10.0) -> None:
        """Block until deploy_compensator_node.py has subscribed.

        Worth waiting for explicitly: ROS drops messages published before a
        subscriber has connected, so without this the first action chunk is
        silently lost. More importantly, if the compensator node was never
        started the robot would simply never move, with nothing in this
        process's log to explain why.
        """
        start = time.time()
        while self._policy_output_publisher.get_num_connections() == 0 and time.time() - start < timeout:
            time.sleep(0.05)

        if self._policy_output_publisher.get_num_connections() == 0:
            print(
                f"Warning: no subscriber on {_protocol.POLICY_OUTPUT_TOPIC} after {timeout}s. "
                "The arms will NOT move until deploy_compensator_node.py is running."
            )
        else:
            print(f"[real_env_cobot_comp] Compensator node connected on {_protocol.POLICY_OUTPUT_TOPIC}")

    def reset(self, *, fake=False):
        # Clear the compensator's rolling history so the first steps of this
        # episode don't look back into the previous one.
        self._reset_publisher.publish(Empty())
        return super().reset(fake=fake)

    def step(self, action, image_embedding=None):
        """Publish (action, image_embedding) for the compensator node.

        `image_embedding` is the frozen pooled PaliGemma/SigLIP feature the VLA
        already computed for this step; when the policy response doesn't carry
        one, the compensator node passes the raw action straight through.
        """
        action = np.asarray(action, dtype=np.float32).reshape(-1)

        if image_embedding is None and not self._warned_missing_embedding:
            self._warned_missing_embedding = True
            print(
                "Warning: policy response has no 'image_embedding'; the compensator "
                "node will pass actions through uncorrected."
            )

        self._policy_output_publisher.publish(_protocol.pack(self._seq, action, image_embedding))
        self._seq = (self._seq + 1) % _protocol.SEQ_MODULUS

        time.sleep(constants.DT)
        return dm_env.TimeStep(
            step_type=dm_env.StepType.MID,
            reward=self.get_reward(),
            discount=None,
            observation=self.get_observation(),
        )

    def move_arm(self, left_action, right_action):
        raise RuntimeError(
            "RealEnvComp must not command the arms directly — deploy_compensator_node.py "
            "owns /master/joint_* and /puppet/joint_* on the compensated path."
        )


def make_real_env(
    init_node,
    *,
    reset_position: Optional[List[float]] = None,
    setup_robots: bool = True,
) -> RealEnvComp:
    return RealEnvComp(init_node, reset_position=reset_position, setup_robots=setup_robots)
