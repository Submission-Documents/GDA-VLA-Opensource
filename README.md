# GDA-VLA: Learning Policy-Compatible Grasp-Depth Adaptation for Tactile-Free Bimanual Carton Manipulation

This repository contains the Cobot Magic grasping and rotation pipelines for the paper *GDA-VLA: Learning Policy-Compatible Grasp-Depth Adaptation for Tactile-Free Bimanual Carton Manipulation*. The high-level policy uses openpi's JAX π₀ implementation; the residual controller is a small PyTorch recurrent network.

## Overview

GDA-VLA adds a learned, policy-compatible grasp-depth correction to a fine-tuned π₀ policy, without force input. Two levels work together:

1. **High-level VLA** — a π₀ model fine-tuned on whole-trajectory grasp-depth variants (320 trajectories per task) and queried once per 30-action chunk.
2. **Recurrent residual** — a one-layer GRU that, at every control step, predicts a 12-joint residual from the latest visual embedding and the current/lagged actions. The combined target `ã_t = a_t + u_t` then passes through a **planar-displacement guard** that clips the in-plane end-effector displacement to 1 cm per arm.

The GRU is trained on phase-segmented residual labels (3/6/9 mm inward shifts), constructed offline from teleoperated demonstrations. The scripted baselines (S2 phase rule, S3 time rule) replace the learned residual with direct depth escalation under the same guard.

## Repository structure

```
src/openpi/                 openpi fork (JAX π₀ training/serving)
src/openpi/models_pytorch/  GRU / MLP / Transformer compensators (PyTorch)
examples/aloha_real/        robot deployment nodes, operator, planar gate
scripts/                    data augmentation, conversion, training, monitoring
packages/openpi-client/     policy server client (workspace package)
```

## Environment and inputs

Run the commands from this directory in a Linux shell with Python 3.11. Install the training/server environment with:

```bash
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen
```

The lockfile pins LeRobot and the local `openpi-client` workspace package. The FK/IK and data-preparation scripts additionally require Pinocchio (`pip install pin`), SciPy, NumPy and h5py.

The robot needs its ROS 1 workspace, Cobot Magic drivers, camera and joint-state topics, `rospy`, ROS messages and `cv_bridge`. The robot Python dependencies are listed in [examples/aloha_real/requirements.in](examples/aloha_real/requirements.in). Install the local client in the operator environment, or expose `packages/openpi-client/src` on its Python path.

Raw episodes are `episode_0.hdf5` … `episode_79.hdf5`. Each contains `action`, `observations/qpos`, `observations/effort` (14 channels each) and `observations/images/cam_high` (RGB frames). Data, URDF and trained checkpoints are supplied separately.

Set common variables once; they are reused by every step below.

```bash
TASK=grasp                # or TASK=rotate
RAW="/path/to/raw/${TASK}"
URDF=/path/to/aloha_front_tgt.urdf
CFG="pi0_aloha_pen_uncap_${TASK}_fvis_dn1cm"
EXP="pi0_${TASK}_fvis_dn1cm"
PREP=scripts/tools/trans_data_phproxy_torque_origact_trialtorque_fvis
CONV=scripts/convert_cobot_hdf5_to_lerobot
AUG="data/box_trialtorque_${TASK}_fvis_comp_dn1cm"
SEG="data/box_trialtorque_${TASK}_fvis_comp"
```

## 1. Train the high-level policy

Each of the 80 demonstrations yields four whole-trajectory variants (320 trajectories per task). The [offset schedule](scripts/tools/grasp_depth_offsets.py) uses `d_k = 10 sin(πk/5) mm` at global index `k`; positive offsets move both arms inward, negative outward, zero retains the demonstrated action. The HDF5 attribute `grasp_depth_offset_m` records the signed offset in meters.

```bash
python "${PREP}_${TASK}_compensate_dn1cm.py" --input_dir "$RAW" --output_dir "$AUG" --urdf "$URDF"
uv run "${CONV}_onlyhigh_${TASK}_fvis_abladir_dn1cm.py" --input-dir "$AUG"
uv run scripts/compute_norm_stats.py --config-name "$CFG"
XLA_PYTHON_CLIENT_MEM_FRACTION=0.8 uv run scripts/train.py "$CFG" --exp-name "$EXP"
VLA_DIR="checkpoints/$CFG/$EXP/14999"
```

The VLA predicts 30 actions per query at a target rate of 30 Hz (one second per chunk). Training runs 15,000 updates and saves the final checkpoint at step `14999`. Keep the full `assets/` directory with `params/` when transferring a checkpoint.

## 2. Train the residual (GRU)

The 80 phase-segmented trajectories in `SEG` provide the GRU labels. For each arm, the first two detected manipulation regions receive 3 mm and 6 mm inward shifts, and a third receives 9 mm; each shift is relative to the demonstrated action, and the residual target is zero outside those regions. The 320 signed variants in `AUG` are for high-level training only.

Precompute the frozen VLA's actions and visual embeddings, then train the GRU for 10,000 updates:

```bash
REPO="aloha_real/box_${TASK}_compensator"
ASSETS="assets/compensator_${TASK}_fvis_dn1cm/$REPO"
CKPT="/path/to/checkpoints/compensator_${TASK}_fvis_dn1cm"

python "${PREP}_${TASK}_compensate.py" --input_dir "$RAW" --output_dir "$SEG" --urdf "$URDF" --start_ep 0 --end_ep 80
uv run python scripts/tools/precompute_vla_actions_compensator.py \
    --args.input-dir "$SEG" --args.policy-config "$CFG" --args.policy-dir "$VLA_DIR" \
    --args.start-ep 0 --args.end-ep 80
uv run "${CONV}_${TASK}_compensator.py" --input-dir "$SEG" --start-ep 0 --end-ep 80
uv run scripts/compute_norm_stats_compensator.py --repo-id "$REPO" --assets-dir "$ASSETS"
uv run scripts/train_compensator.py --exp-name compensator_run1_traj --repo-id "$REPO" \
    --assets-dir "$ASSETS" --checkpoint-base-dir "$CKPT" --num-train-steps 10000 \
    --train-mode trajectory --episode-batch-size 4 --max-seq-len 2048 --past-offset 30
```

The final checkpoint is `$CKPT/compensator_run1_traj/10000`. For the input-modality ablations, add `--modality no_image` or `--modality image_only` with distinct experiment names. The MLP and Transformer variants use `scripts/train_compensator_mlp.py` and `scripts/train_compensator_transformer.py`.

## 3. Serve and deploy

Start the policy server with the same configuration and checkpoint used for precomputation:

```bash
uv run scripts/serve_policy.py policy:checkpoint --policy.config "$CFG" --policy.dir "$VLA_DIR"
```

Copy the trained GRU checkpoint to the robot. It should contain `model.pt`, `assets/norm_stats.json` and `assets/noise_scale.json`. Run the gated controller and the operator in separate terminals:

```bash
export PYTHONPATH="$PWD/src:$PWD/packages/openpi-client/src:${PYTHONPATH:-}"
python -m examples.aloha_real.deploy_compensator_node_gated \
    --compensator_dir /path/to/compensator_long/10000 \
    --urdf /path/to/aloha_front_tgt.urdf \
    --gate_threshold 0.01 --memory_mode long --past_offset 30 --device cuda
```

```bash
python -m examples.aloha_real.main --args.host "$SERVER" --args.use-compensator
```

Both GRU deployment paths default to CUDA (pass `--device cpu` for CPU inference). The GRU updates on every received command using the latest query's visual embedding; the VLA is queried once per chunk. The 30-step GRU lag and the 30-action chunk each span one second at 30 Hz. An episode reset discards any remaining actions.

To record rollouts, start the monitor in another terminal with a fresh episode index. It samples control and camera topics independently at 30 Hz by default.

```bash
python scripts/tools/record_gate_monitor.py --dataset_dir data/rollouts \
    --task_name gru_gated_nar --episode_idx 0 --max_timesteps 1200 --control_rate 30 --image_rate 30
```

## 4. Scripted baselines (S2 / S3)

Run a scripted controller in place of the GRU node (use `deploy_rule_controller_rotate_node` for rotation). Both modes apply the same 1 cm XY gate after the closure rule.

```bash
# S2: phase-heuristic incrementor
python -m examples.aloha_real.deploy_rule_controller_node --mode adaptive --urdf "$URDF" --gate_threshold 0.01
# S3: time-driven ramp (0 → 10 mm over 30 s)
python -m examples.aloha_real.deploy_rule_controller_node --mode naive --urdf "$URDF" --gate_threshold 0.01 --ramp_time 30 --ramp_max 0.01
```

For high-level-only evaluation (π₀ / π₀-aug baselines), run the operator with the local gate. The plain π₀ and π₀.₅ baselines use 80 raw demonstrations per task, converted with `scripts/convert_cobot_hdf5_to_lerobot_onlyhigh_grasp.py` (grasp) and `scripts/convert_cobot_hdf5_to_lerobot_onlyhigh_rotate_trialtorque.py` (rotation):

```bash
python -m examples.aloha_real.main --args.host "$SERVER" --args.urdf "$URDF" --args.gate-threshold 0.01
```

All deployment paths require finite joint positions from both arms within a 100 ms freshness limit. After clipping, the gate re-checks the final XY targets; if feedback expires, a solve fails, or either arm exceeds the threshold, the node skips both publications for that step.

## 5. Rotation direct-imitation ablation

Train a separate π₀ policy to imitate the inward-adjusted rotation actions directly (no GRU, embedding cache or online residual):

```bash
RAW=/path/to/raw/rotate
URDF=/path/to/aloha_front_tgt.urdf
DIRECT_DATA=data/box_trialtorque_rotate_fvis_comp_abla
DIRECT_CFG=pi0_aloha_pen_uncap_rotate_fvis_abladir
DIRECT_EXP=pi0_rotate_fvis_abladir

python scripts/tools/trans_data_phproxy_torque_origact_trialtorque_fvis_rotate_compensate.py \
    --input_dir "$RAW" --output_dir "$DIRECT_DATA" --urdf "$URDF" --start_ep 0 --end_ep 80
uv run scripts/convert_cobot_hdf5_to_lerobot_onlyhigh_rotate_fvis_abladir.py --input-dir "$DIRECT_DATA"
uv run scripts/compute_norm_stats.py --config-name "$DIRECT_CFG"
XLA_PYTHON_CLIENT_MEM_FRACTION=0.8 uv run scripts/train.py "$DIRECT_CFG" --exp-name "$DIRECT_EXP"
```

Serve the final checkpoint and run the direct operator with the same 1 cm planar gate:

```bash
DIRECT_DIR="checkpoints/$DIRECT_CFG/$DIRECT_EXP/14999"
uv run scripts/serve_policy.py policy:checkpoint --policy.config "$DIRECT_CFG" --policy.dir "$DIRECT_DIR"
python -m examples.aloha_real.main --args.host "$SERVER" --args.urdf "$URDF" --args.gate-threshold 0.01
```

## 6. Guard sweep analysis

`scripts/tools/compute_gate_torque_stats.py` computes per-rollout peak end-effector moment statistics (`M_x`, `M_y`) for the guard-threshold sweep from recorded HDF5 and the URDF:

```bash
python scripts/tools/compute_gate_torque_stats.py --input-dir /path/to/sweep --urdf "$URDF" --json sweep.json
```

## Acknowledgments

This project builds on [openpi](https://github.com/Physical-Intelligence/openpi) by Physical Intelligence, and uses the Gemma model (Google, [Gemma Terms of Use](LICENSE_GEMMA.txt)) and SigLIP model code (Copyright 2024 Big Vision Authors). See [NOTICE](NOTICE) for full attribution.

## License

The code is licensed under the [Apache License 2.0](LICENSE). The Gemma model weights are subject to the [Gemma Terms of Use](LICENSE_GEMMA.txt) and are not distributed with this repository.
