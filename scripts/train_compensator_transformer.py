#!/usr/bin/env python3
"""GPU1 training script for the Transformer action compensator.

Same data pipeline and training logic as train_compensator.py, but uses
the Transformer-based model (src/openpi/models_pytorch/transformer_compensator.py)
instead of the GRU. Total parameter count is similar (~4M).

Usage:
    python scripts/train_compensator_transformer.py --exp-name my_run \\
        --repo-id aloha_real/box_grasp_compensator_dn1cm \\
        --assets-dir assets/compensator_grasp_fvis_dn1cm/aloha_real/box_grasp_compensator_dn1cm
"""

import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

import dataclasses
import json
import logging
import pathlib
import random
import shutil

import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import tqdm
import tyro

from openpi.models_pytorch import transformer_compensator
from openpi.shared import normalize


@dataclasses.dataclass
class Args:
    exp_name: str = tyro.MISSING
    repo_id: str = "aloha_real/box_grasp_compensator_dn1cm"
    assets_dir: str = "assets/compensator_grasp_fvis_dn1cm/aloha_real/box_grasp_compensator_dn1cm"
    checkpoint_base_dir: str = "checkpoints/compensator_grasp_fvis_dn1cm_transformer"

    past_offset: int = 30
    jitter_scale: int = 0
    noise_frac: float = 0.1

    # Transformer hyperparams (tuned to ~4M params)
    d_model: int = 384
    nhead: int = 4
    num_layers: int = 2
    dim_feedforward: int = 768
    cnn_out_channels: int = 64

    batch_size: int = 64
    lr: float = 1e-4
    num_train_steps: int = 20_000
    num_workers: int = 4
    seed: int = 42

    log_interval: int = 100
    save_interval: int = 1000
    overwrite: bool = False


def _strip_gripper(x14: torch.Tensor) -> torch.Tensor:
    return torch.cat([x14[..., 0:6], x14[..., 7:13]], dim=-1)


class CompensatorTrajectoryDataset(Dataset):
    """Per-trajectory selection: look up the frame past_offset steps earlier
    (optionally jittered), clamped to stay within the same episode.
    """

    def __init__(self, repo_id: str, past_offset: int, jitter_scale: int):
        self._dataset = lerobot_dataset.LeRobotDataset(repo_id)
        self._past_offset = past_offset
        self._jitter_scale = jitter_scale

        episode_index = np.asarray(self._dataset.hf_dataset["episode_index"])
        episode_start_for_frame = np.zeros(len(episode_index), dtype=np.int64)
        cur_start = 0
        last_ep = None
        for i, ep in enumerate(episode_index):
            if ep != last_ep:
                cur_start = i
                last_ep = ep
            episode_start_for_frame[i] = cur_start
        self._episode_start_for_frame = episode_start_for_frame

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, idx: int) -> dict:
        episode_start = int(self._episode_start_for_frame[idx])
        offset = self._past_offset + random.randint(-self._jitter_scale, self._jitter_scale)
        past_idx = max(episode_start, idx - offset)

        cur_frame = self._dataset[idx]
        past_frame = self._dataset[past_idx]

        cur_action = _strip_gripper(cur_frame["vla_pred_actions"])
        past_action = _strip_gripper(past_frame["vla_pred_actions"])
        cur_image_embedding = cur_frame["siglip_embedding"]
        past_image_embedding = past_frame["siglip_embedding"]

        actions_12 = _strip_gripper(cur_frame["actions"])
        new_actions_12 = _strip_gripper(cur_frame["new_actions"])
        target_raw = new_actions_12 - actions_12

        return {
            "cur_action": cur_action,
            "past_action": past_action,
            "cur_image_embedding": cur_image_embedding,
            "past_image_embedding": past_image_embedding,
            "target_raw": target_raw,
        }


def main(args: Args) -> None:
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    checkpoint_dir = pathlib.Path(args.checkpoint_base_dir) / args.exp_name
    if checkpoint_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"{checkpoint_dir} already exists. Pass --overwrite to replace it.")
        shutil.rmtree(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    norm_stats = normalize.load(args.assets_dir)["compensator_delta"]
    mean = torch.tensor(norm_stats.mean, dtype=torch.float32, device=device)
    std = torch.tensor(norm_stats.std, dtype=torch.float32, device=device)

    noise_scale = json.loads((pathlib.Path(args.assets_dir) / "noise_scale.json").read_text())
    max_abs = torch.tensor(noise_scale["max_abs"], dtype=torch.float32, device=device)
    noise_std = args.noise_frac * max_abs

    dataset = CompensatorTrajectoryDataset(args.repo_id, args.past_offset, args.jitter_scale)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, drop_last=True
    )

    config = transformer_compensator.CompensatorConfig(
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        cnn_out_channels=args.cnn_out_channels,
    )
    model = transformer_compensator.TransformerCompensator(config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logging.info(f"TransformerCompensator: {n_params:,} parameters")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_train_steps)
    loss_fn = torch.nn.MSELoss()
    loss_history: list[tuple[int, float]] = []

    step = 0
    pbar = tqdm.tqdm(total=args.num_train_steps, desc="train_compensator_transformer")
    while step < args.num_train_steps:
        for batch in loader:
            if step >= args.num_train_steps:
                break

            cur_action = batch["cur_action"].to(device)
            past_action = batch["past_action"].to(device)
            cur_image_embedding = batch["cur_image_embedding"].to(device)
            past_image_embedding = batch["past_image_embedding"].to(device)
            target_raw = batch["target_raw"].to(device)

            noise = torch.randn_like(target_raw) * noise_std
            target_normalized = (target_raw + noise - mean) / (std + 1e-6)

            pred = model(cur_action, cur_image_embedding, past_action, past_image_embedding)
            loss = loss_fn(pred, target_normalized)
            loss_history.append((step, loss.item()))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            if step % args.log_interval == 0:
                logging.info(f"step={step} loss={loss.item():.6f} lr={scheduler.get_last_lr()[0]:.2e}")

            if step > 0 and (step % args.save_interval == 0 or step == args.num_train_steps - 1):
                _save_checkpoint(checkpoint_dir, step, model, args.assets_dir)

            step += 1
            pbar.update(1)
    pbar.close()

    _save_checkpoint(checkpoint_dir, args.num_train_steps, model, args.assets_dir)
    _save_loss_curve(checkpoint_dir, loss_history)


def _save_loss_curve(checkpoint_dir: pathlib.Path, loss_history: list[tuple[int, float]]) -> None:
    """Write the per-step training-loss curve to CSV in the run directory."""
    path = checkpoint_dir / "loss_curve.csv"
    with path.open("w") as f:
        f.write("step,loss\n")
        for step, loss in loss_history:
            f.write(f"{step},{loss:.8f}\n")
    logging.info("Saved loss curve -> %s (%d points)", path, len(loss_history))


def _save_checkpoint(checkpoint_dir: pathlib.Path, step: int,
                      model: transformer_compensator.TransformerCompensator, assets_dir: str) -> None:
    step_dir = checkpoint_dir / str(step)
    step_dir.mkdir(parents=True, exist_ok=True)

    transformer_compensator.save(str(step_dir / "model.pt"), model)

    assets_out = step_dir / "assets"
    assets_out.mkdir(parents=True, exist_ok=True)
    shutil.copy(pathlib.Path(assets_dir) / "norm_stats.json", assets_out / "norm_stats.json")
    shutil.copy(pathlib.Path(assets_dir) / "noise_scale.json", assets_out / "noise_scale.json")

    logging.info(f"Saved checkpoint -> {step_dir}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
