"""Signed whole-trajectory target offsets for the high-level VLA."""

import math

D_AUG_M = 0.01  # 10 mm per arm (1 cm), positive inward
VARIANTS_PER_EPISODE = 4


def trajectory_offsets(episode_index):
    """Yield global HDF5 indices and per-arm offsets in meters, positive inward.

    Uses the original sinusoidal schedule d_k = D_AUG_M * sin(pi * k / 5) at
    global index k, matching the pi05_CE data-generation script.
    """
    start = episode_index * VARIANTS_PER_EPISODE
    for index in range(start, start + VARIANTS_PER_EPISODE):
        # Global indexing makes partial regeneration match a full dataset run.
        yield index, D_AUG_M * math.sin(math.pi * index / 5.0)
