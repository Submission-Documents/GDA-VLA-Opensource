"""Compute normalization stats for the GRU action compensator's target signal
(new_actions - actions), following the same interface as scripts/compute_norm_stats.py.

Unlike the main pipeline, this is not routed through the TrainConfig/DataConfig
registry — the compensator dataset/model live outside it — so this script loads
the LeRobot dataset directly.

The dataset stores `actions`/`new_actions` as 14-dim (gripper dims zero-inserted at
indices 6, 13, per repo convention). The compensator model predicts a 12-dim
(arm-only) residual, so gripper dims are stripped here BEFORE computing stats —
this keeps norm_stats/noise_scale exactly 12-dim, matching the model's output
dimensionality with no index-mapping needed downstream.

Saves:
  - <assets_dir>/norm_stats.json   {"compensator_delta": NormStats(mean, std, q01, q99)}
                                    via openpi.shared.normalize.save, identical format
                                    to the main pipeline's compute_norm_stats.py.
  - <assets_dir>/noise_scale.json  {"max_abs": [...12 floats...]} per-dimension max
                                    |delta|, used to scale the 10%-of-max training noise.

Usage:
    uv run scripts/compute_norm_stats_compensator.py \\
        --repo-id aloha_real/box_grasp_compensator \\
        --assets-dir assets/compensator_grasp_fvis_dn1cm/aloha_real/box_grasp_compensator
"""

import dataclasses
import json
import logging
import pathlib

import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
import numpy as np
import torch
import tqdm
import tyro

from openpi.shared import normalize


@dataclasses.dataclass
class Args:
    repo_id: str = "aloha_real/box_grasp_compensator"
    assets_dir: str = "assets/compensator_grasp_fvis_dn1cm/aloha_real/box_grasp_compensator"
    batch_size: int = 256
    num_workers: int = 4


def main(args: Args) -> None:
    dataset = lerobot_dataset.LeRobotDataset(args.repo_id)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    stats = normalize.RunningStats()
    max_abs = None

    def strip_gripper(x14: np.ndarray) -> np.ndarray:
        return np.concatenate([x14[:, 0:6], x14[:, 7:13]], axis=-1)

    for batch in tqdm.tqdm(loader, desc="Computing compensator norm stats"):
        actions = strip_gripper(np.asarray(batch["actions"], dtype=np.float32))
        new_actions = strip_gripper(np.asarray(batch["new_actions"], dtype=np.float32))
        delta = new_actions - actions

        stats.update(delta)

        batch_max_abs = np.max(np.abs(delta), axis=0)
        max_abs = batch_max_abs if max_abs is None else np.maximum(max_abs, batch_max_abs)

    norm_stats = {"compensator_delta": stats.get_statistics()}
    normalize.save(args.assets_dir, norm_stats)
    logging.info(f"Saved norm_stats.json -> {args.assets_dir}")

    noise_scale_path = pathlib.Path(args.assets_dir) / "noise_scale.json"
    noise_scale_path.parent.mkdir(parents=True, exist_ok=True)
    noise_scale_path.write_text(json.dumps({"max_abs": max_abs.tolist()}, indent=2))
    logging.info(f"Saved noise_scale.json -> {noise_scale_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
