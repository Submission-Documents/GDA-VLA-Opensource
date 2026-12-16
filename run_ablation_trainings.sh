#!/usr/bin/env bash
# Train the full GRU and four architecture/modality comparisons for both tasks.
set -euo pipefail

GRASP_BASE=checkpoints/compensator_grasp_fvis_dn1cm
GRASP_REPO=aloha_real/box_grasp_compensator
GRASP_ASSETS=assets/compensator_grasp_fvis_dn1cm/aloha_real/box_grasp_compensator

ROTATE_BASE=checkpoints/compensator_rotate_fvis_dn1cm
ROTATE_REPO=aloha_real/box_rotate_compensator
ROTATE_ASSETS=assets/compensator_rotate_fvis_dn1cm/aloha_real/box_rotate_compensator

STEPS=10000

# ---------- Grasp ----------
echo "== [1/10] grasp: GRU full =="
uv run scripts/train_compensator.py --exp-name my_full_val --modality full \
    --repo-id "$GRASP_REPO" --assets-dir "$GRASP_ASSETS" \
    --checkpoint-base-dir "$GRASP_BASE" --num-train-steps "$STEPS"

echo "== [2/10] grasp: GRU no_image =="
uv run scripts/train_compensator.py --exp-name my_noimg_val --modality no_image \
    --repo-id "$GRASP_REPO" --assets-dir "$GRASP_ASSETS" \
    --checkpoint-base-dir "$GRASP_BASE" --num-train-steps "$STEPS"

echo "== [3/10] grasp: GRU image_only =="
uv run scripts/train_compensator.py --exp-name my_imgonly_val --modality image_only \
    --repo-id "$GRASP_REPO" --assets-dir "$GRASP_ASSETS" \
    --checkpoint-base-dir "$GRASP_BASE" --num-train-steps "$STEPS"

echo "== [4/10] grasp: Transformer =="
uv run scripts/train_compensator_transformer.py --exp-name my_transformer_val \
    --repo-id "$GRASP_REPO" --assets-dir "$GRASP_ASSETS" \
    --checkpoint-base-dir "$GRASP_BASE" --num-train-steps "$STEPS"

echo "== [5/10] grasp: MLP =="
uv run scripts/train_compensator_mlp.py --exp-name my_mlp_val \
    --repo-id "$GRASP_REPO" --assets-dir "$GRASP_ASSETS" \
    --checkpoint-base-dir "$GRASP_BASE" --num-train-steps "$STEPS"

# ---------- Rotate ----------
echo "== [6/10] rotate: GRU full =="
uv run scripts/train_compensator.py --exp-name my_full_val --modality full \
    --repo-id "$ROTATE_REPO" --assets-dir "$ROTATE_ASSETS" \
    --checkpoint-base-dir "$ROTATE_BASE" --num-train-steps "$STEPS"

echo "== [7/10] rotate: GRU no_image =="
uv run scripts/train_compensator.py --exp-name my_noimg_val --modality no_image \
    --repo-id "$ROTATE_REPO" --assets-dir "$ROTATE_ASSETS" \
    --checkpoint-base-dir "$ROTATE_BASE" --num-train-steps "$STEPS"

echo "== [8/10] rotate: GRU image_only =="
uv run scripts/train_compensator.py --exp-name my_imgonly_val --modality image_only \
    --repo-id "$ROTATE_REPO" --assets-dir "$ROTATE_ASSETS" \
    --checkpoint-base-dir "$ROTATE_BASE" --num-train-steps "$STEPS"

echo "== [9/10] rotate: Transformer =="
uv run scripts/train_compensator_transformer.py --exp-name my_transformer_val \
    --repo-id "$ROTATE_REPO" --assets-dir "$ROTATE_ASSETS" \
    --checkpoint-base-dir "$ROTATE_BASE" --num-train-steps "$STEPS"

echo "== [10/10] rotate: MLP =="
uv run scripts/train_compensator_mlp.py --exp-name my_mlp_val \
    --repo-id "$ROTATE_REPO" --assets-dir "$ROTATE_ASSETS" \
    --checkpoint-base-dir "$ROTATE_BASE" --num-train-steps "$STEPS"
