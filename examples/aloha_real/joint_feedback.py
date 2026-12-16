"""Latest arm measurements for the planar gate, shared by all ROS paths."""

import time

import numpy as np


class GateRejected(Exception):
    """Neither arm may publish a command for this control step."""


class JointFeedback:
    # Two nominal control periods. Use receipt time independently of ROS clock resets.
    MAX_AGE_SECONDS = 0.1

    def __init__(self):
        self._left = None
        self._right = None

    def update_left(self, msg):
        self._left = (time.monotonic(), msg)

    def update_right(self, msg):
        self._right = (time.monotonic(), msg)

    def read(self):
        samples = (self._left, self._right)
        now = time.monotonic()
        arms = []
        for sample in samples:
            if sample is None or now - sample[0] > self.MAX_AGE_SECONDS:
                raise GateRejected("missing or stale arm feedback")
            try:
                positions = np.asarray(sample[1].position, dtype=np.float64)
            except (AttributeError, ValueError, TypeError, OverflowError) as exc:
                raise GateRejected("malformed joint feedback") from exc
            if positions.shape not in ((6,), (7,)) or not np.isfinite(positions).all():
                raise GateRejected("invalid joint feedback")
            arms.append(positions[:6])
        return np.concatenate(arms)
