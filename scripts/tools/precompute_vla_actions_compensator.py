#!/usr/bin/env python3
"""GPU0 precompute step for the GRU action compensator.

Use the same augmented VLA configuration and checkpoint as scripts/serve_policy.py.
Replay the phase-segmented episodes from *_compensate.py once per recorded frame.
Keep the original actions and inward-adjusted new_actions as the label pair.

For each timestep this caches, in-place into the same episode HDF5:
  - vla_pred_actions        (N, 14)   the VLA's first predicted action from that exact state
  - siglip_image_embedding  (N, 2048) the frozen, pooled PaliGemma/SigLIP cam_high embedding
                                      (see the `image_embedding` output added to
                                      `Pi0.sample_actions_with_attn` / `Policy.infer()`)

No separate vision encoder is used — the embedding comes from the VLA's own
forward pass, reused as-is (frozen, no gradient).

Usage (set TASK to grasp or rotate):
    TASK=grasp
    CFG="pi0_aloha_pen_uncap_${TASK}_fvis_dn1cm"
    VLA_DIR="checkpoints/$CFG/pi0_${TASK}_fvis_dn1cm/14999"
    uv run python scripts/tools/precompute_vla_actions_compensator.py \\
        --args.input-dir "data/box_trialtorque_${TASK}_fvis_comp" \\
        --args.policy-config "$CFG" --args.policy-dir "$VLA_DIR" \\
        --args.start-ep 0 --args.end-ep 80
"""

import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import dataclasses
import logging

import einops
import h5py
import numpy as np
import tyro
from openpi_client import image_tools

from openpi.policies import policy_config as _policy_config
from openpi.training import config as _config


@dataclasses.dataclass
class Args:
    input_dir: str = "data/box_trialtorque_grasp_fvis_comp"
    episode_prefix: str = "episode_"
    start_ep: int = 0
    end_ep: int = 80

    policy_config: str = "pi0_aloha_pen_uncap_grasp_fvis_dn1cm"
    policy_dir: str = ""

    render_height: int = 224
    render_width: int = 224

    action_dim: int = 14
    image_embedding_dim: int = 2048


def _build_observation(state_14d: np.ndarray, cam_high: np.ndarray, render_height: int, render_width: int) -> dict:
    """Matches HDF5ReplayEnvironmentFvisdata.get_observation in hdf5_replay_fvisdata.py."""
    img = image_tools.convert_to_uint8(image_tools.resize_with_pad(cam_high, render_height, render_width))
    processed_image = einops.rearrange(img, "h w c -> c h w")

    state = state_14d.copy()
    state[6] = 0.0
    state[13] = 0.0

    return {"state": state, "images": {"cam_high": processed_image}}


def process_episode(args: Args, policy, episode: int) -> None:
    filepath = os.path.join(args.input_dir, f"{args.episode_prefix}{episode}.hdf5")
    if not os.path.exists(filepath):
        logging.warning(f"Skipping missing episode file: {filepath}")
        return

    with h5py.File(filepath, "r+") as f:
        state = np.array(f["observations"]["state"], dtype=np.float32)
        cam_high = np.array(f["observations"]["images"]["cam_high"])
        n = state.shape[0]

        vla_pred_actions = np.zeros((n, args.action_dim), dtype=np.float32)
        siglip_image_embedding = np.zeros((n, args.image_embedding_dim), dtype=np.float32)

        for t in range(n):
            obs = _build_observation(state[t], cam_high[t], args.render_height, args.render_width)
            result = policy.infer(obs)
            vla_pred_actions[t] = np.asarray(result["actions"][0], dtype=np.float32)
            siglip_image_embedding[t] = np.asarray(result["image_embedding"][0], dtype=np.float32)

        for key, data in (
            ("vla_pred_actions", vla_pred_actions),
            ("siglip_image_embedding", siglip_image_embedding),
        ):
            if key in f:
                del f[key]
            f.create_dataset(key, data=data)

        # Record which policy produced the cached inputs, separately from the IK labels.
        f.attrs["vla_policy_config"] = args.policy_config
        f.attrs["vla_policy_dir"] = str(args.policy_dir)

    logging.info(f"Episode {episode}: cached vla_pred_actions/siglip_image_embedding for {n} steps -> {filepath}")


def main(args: Args) -> None:
    if not args.policy_dir:
        raise ValueError("--args.policy-dir is required. Use the same step directory as serve_policy.py.")

    train_config = _config.get_config(args.policy_config)
    policy = _policy_config.create_trained_policy(train_config, args.policy_dir)

    for ep in range(args.start_ep, args.end_ep):
        process_episode(args, policy, ep)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    tyro.cli(main)
