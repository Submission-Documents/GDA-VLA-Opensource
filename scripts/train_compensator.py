#!/usr/bin/env python3
"""GPU1 training script for the GRU action compensator.

Trains a small standalone PyTorch GRU (src/openpi/models_pytorch/gru_compensator.py)
to imitate (new_actions - actions) — the gap between the demonstrated action and
the inward-adjusted action computed by the phase-segmented labeler —
from the VLA's own predicted actions and frozen SigLIP/PaliGemma image embeddings,
using the current embedding and actions from the current step and 30 steps earlier.

Trajectory training unrolls one GRU update per frame, with zero initial hidden
state per episode. The action lag is clamped to the first frame of each episode.

Usage:
    python scripts/train_compensator.py --exp-name compensator_run1_traj \\
        --repo-id aloha_real/box_grasp_compensator \\
        --assets-dir assets/compensator_grasp_fvis_dn1cm/aloha_real/box_grasp_compensator \\
        --num-train-steps 10000 --past-offset 30 --train-mode trajectory --episode-batch-size 4 --max-seq-len 2048

Input-modality ablations reuse the same data, regression target, XY gate, and
hyperparameters and only change --modality:
    --modality full        (default) fused action+image GRU
    --modality no_image    action-only GRU (image embeddings are ignored)
    --modality image_only  vision-only GRU (the action pair is ignored)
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

from openpi.models_pytorch import gru_compensator
from openpi.shared import normalize


@dataclasses.dataclass
class Args:
    exp_name: str = tyro.MISSING
    repo_id: str = "aloha_real/box_grasp_compensator"
    assets_dir: str = "assets/compensator_grasp_fvis_dn1cm/aloha_real/box_grasp_compensator"
    checkpoint_base_dir: str = "checkpoints/compensator_grasp_fvis_dn1cm"

    past_offset: int = 30
    jitter_scale: int = 0
    noise_frac: float = 0.1

    gru_hidden_size: int = 512
    cnn_out_channels: int = 64
    # Input-modality ablation: "full" (default) | "no_image" (action-only) | "image_only" (vision-only).
    modality: str = "full"

    # Training mode: "pair" = random 2-frame pairs with h_0=0 every sample (the
    # original short-memory setup); "trajectory" = full-episode sequences with a
    # persistent hidden state (long-memory training, matches --memory_mode long
    # at deployment).
    train_mode: str = "trajectory"

    batch_size: int = 64
    # Trajectory-mode only:
    episode_batch_size: int = 4
    max_seq_len: int = 2048
    lr: float = 1e-4
    num_train_steps: int = 10_000
    num_workers: int = 4
    seed: int = 42

    log_interval: int = 100
    save_interval: int = 1000
    overwrite: bool = False


def _strip_gripper(x14: torch.Tensor) -> torch.Tensor:
    return torch.cat([x14[..., 0:6], x14[..., 7:13]], dim=-1)


def _strip_gripper_np(x14: np.ndarray) -> np.ndarray:
    return np.concatenate([x14[..., 0:6], x14[..., 7:13]], axis=-1)


def _resolve_modality(modality: str) -> tuple[bool, bool]:
    """Map a modality string to (use_image, use_action)."""
    if modality == "full":
        return True, True
    if modality == "no_image":
        return False, True
    if modality == "image_only":
        return True, False
    raise ValueError(
        f"Unknown modality '{modality}'; expected 'full', 'no_image', or 'image_only'."
    )


class CompensatorTrajectoryDataset(Dataset):
    """Per-trajectory selection: look up the frame past_offset steps earlier
    (optionally jittered), clamped to stay within the same episode.

    For local_t < past_offset (near the start of an episode), the clamp
    naturally resolves to the episode's own first frame (local_t=0), per the
    stated rule for the beginning of a trajectory.
    """

    def __init__(self, repo_id: str, past_offset: int, jitter_scale: int):
        self._dataset = lerobot_dataset.LeRobotDataset(repo_id)
        self._past_offset = past_offset
        self._jitter_scale = jitter_scale

        # NOTE: "episode_index" is a standard per-frame column in the LeRobot
        # dataset schema. If a future lerobot version renames/moves this,
        # this is the one spot to update.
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


class CompensatorEpisodeDataset(Dataset):
    """Groups frames by episode; each sample is one full episode sequence.

    Unlike ``CompensatorTrajectoryDataset`` (which emits random (past, cur)
    pairs), this returns the *entire* episode as a sequence so the GRU can be
    unrolled over time with a persistent hidden state (long-memory training).
    Episodes longer than ``max_seq_len`` are truncated at the tail; a custom
    collate pads each batch to the longest episode in it.
    """

    def __init__(self, repo_id: str, max_seq_len: int):
        self._dataset = lerobot_dataset.LeRobotDataset(repo_id)
        self._max_seq_len = max_seq_len

        episode_index = np.asarray(self._dataset.hf_dataset["episode_index"])
        starts = [0] + list(np.where(episode_index[1:] != episode_index[:-1])[0] + 1) + [len(episode_index)]
        self._episodes: list[tuple[int, int]] = []
        for s, e in zip(starts[:-1], starts[1:]):
            end = min(e, s + self._max_seq_len)
            self._episodes.append((s, end))
            if end < e:
                logging.warning(
                    "Episode [%d, %d) exceeds max_seq_len=%d; truncating tail (%d frames dropped).",
                    s, e, self._max_seq_len, e - end,
                )

    def __len__(self) -> int:
        return len(self._episodes)

    def __getitem__(self, idx: int) -> dict:
        start, end = self._episodes[idx]
        frames = [self._dataset[i] for i in range(start, end)]

        cur_actions = np.stack([
            _strip_gripper_np(np.asarray(f["vla_pred_actions"], dtype=np.float32)) for f in frames
        ])
        embeddings = np.stack([np.asarray(f["siglip_embedding"], dtype=np.float32) for f in frames])
        actions_12 = np.stack([
            _strip_gripper_np(np.asarray(f["actions"], dtype=np.float32)) for f in frames
        ])
        new_actions_12 = np.stack([
            _strip_gripper_np(np.asarray(f["new_actions"], dtype=np.float32)) for f in frames
        ])

        return {
            "cur_actions": cur_actions,                   # (L, 12)
            "embeddings": embeddings,                     # (L, emb)
            "targets": new_actions_12 - actions_12,       # (L, 12)
        }


def _collate_episodes(batch: list[dict]) -> dict:
    """Pad a batch of variable-length episodes to the longest in the batch."""
    max_len = max(b["cur_actions"].shape[0] for b in batch)
    n_batch = len(batch)
    action_dim = batch[0]["cur_actions"].shape[1]
    emb_dim = batch[0]["embeddings"].shape[1]

    cur_actions = np.zeros((n_batch, max_len, action_dim), dtype=np.float32)
    embeddings = np.zeros((n_batch, max_len, emb_dim), dtype=np.float32)
    targets = np.zeros((n_batch, max_len, action_dim), dtype=np.float32)
    mask = np.zeros((n_batch, max_len), dtype=np.float32)

    for i, item in enumerate(batch):
        length = item["cur_actions"].shape[0]
        cur_actions[i, :length] = item["cur_actions"]
        embeddings[i, :length] = item["embeddings"]
        targets[i, :length] = item["targets"]
        mask[i, :length] = 1.0

    return {
        "cur_actions": torch.from_numpy(cur_actions),
        "embeddings": torch.from_numpy(embeddings),
        "targets": torch.from_numpy(targets),
        "mask": torch.from_numpy(mask),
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

    if args.train_mode == "trajectory":
        dataset = CompensatorEpisodeDataset(args.repo_id, args.max_seq_len)
        loader = DataLoader(
            dataset, batch_size=args.episode_batch_size, shuffle=True,
            num_workers=args.num_workers, collate_fn=_collate_episodes, drop_last=False,
        )
    else:
        dataset = CompensatorTrajectoryDataset(args.repo_id, args.past_offset, args.jitter_scale)
        loader = DataLoader(
            dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, drop_last=True
        )

    use_image, use_action = _resolve_modality(args.modality)
    config = gru_compensator.CompensatorConfig(
        gru_hidden_size=args.gru_hidden_size,
        cnn_out_channels=args.cnn_out_channels,
        use_image=use_image,
        use_action=use_action,
    )
    model = gru_compensator.GRUCompensator(config).to(device)
    logging.info(
        "GRUCompensator modality=%s (use_image=%s, use_action=%s), train_mode=%s",
        args.modality, use_image, use_action, args.train_mode,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_train_steps)
    loss_fn = torch.nn.MSELoss()
    loss_history: list[tuple[int, float]] = []

    step = 0
    pbar = tqdm.tqdm(total=args.num_train_steps, desc="train_compensator")
    while step < args.num_train_steps:
        for batch in loader:
            if step >= args.num_train_steps:
                break

            if args.train_mode == "trajectory":
                cur_actions = batch["cur_actions"].to(device)      # (B, L, 12)
                embeddings = batch["embeddings"].to(device)        # (B, L, emb)
                target_raw = batch["targets"].to(device)           # (B, L, 12)
                mask = batch["mask"].to(device)                    # (B, L)

                noise = torch.randn_like(target_raw) * noise_std
                target_normalized = (target_raw + noise - mean) / (std + 1e-6)

                pred = model.forward_sequence(cur_actions, embeddings, args.past_offset)  # (B, L, 12)
                se = (pred - target_normalized) ** 2
                loss = (se * mask.unsqueeze(-1)).sum() / (mask.sum() + 1e-8)
            else:
                cur_action = batch["cur_action"].to(device)
                past_action = batch["past_action"].to(device)
                cur_image_embedding = batch["cur_image_embedding"].to(device)
                past_image_embedding = batch["past_image_embedding"].to(device)
                target_raw = batch["target_raw"].to(device)

                noise = torch.randn_like(target_raw) * noise_std
                target_normalized = (target_raw + noise - mean) / (std + 1e-6)

                pred = model(cur_action, cur_image_embedding, past_action, past_image_embedding)
                loss = loss_fn(pred, target_normalized)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            # Log and save by completed optimizer updates.
            step += 1
            loss_history.append((step, loss.item()))

            if step % args.log_interval == 0:
                logging.info(f"step={step} loss={loss.item():.6f} lr={scheduler.get_last_lr()[0]:.2e}")

            if step < args.num_train_steps and step % args.save_interval == 0:
                _save_checkpoint(checkpoint_dir, step, model, args.assets_dir)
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


def _save_checkpoint(checkpoint_dir: pathlib.Path, step: int, model: gru_compensator.GRUCompensator, assets_dir: str) -> None:
    step_dir = checkpoint_dir / str(step)
    step_dir.mkdir(parents=True, exist_ok=True)

    gru_compensator.save(str(step_dir / "model.pt"), model)

    assets_out = step_dir / "assets"
    assets_out.mkdir(parents=True, exist_ok=True)
    shutil.copy(pathlib.Path(assets_dir) / "norm_stats.json", assets_out / "norm_stats.json")
    shutil.copy(pathlib.Path(assets_dir) / "noise_scale.json", assets_out / "noise_scale.json")

    logging.info(f"Saved checkpoint -> {step_dir}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
