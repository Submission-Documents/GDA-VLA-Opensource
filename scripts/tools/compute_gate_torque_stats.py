#!/usr/bin/env python3
# -- coding: UTF-8 --
"""Per-arm peak end-effector moments (Mx, My), grouped by gate depth.

Reads the *split* gate-monitor state HDF5s (images already stripped) named
``episode_xy.hdf5`` where ``x`` is the rollout index and ``y`` is the gate-depth
index: 0/1/2/3/4 -> 0.006/0.008/0.010/0.012/0.014 m.

For every episode the end-effector wrench is estimated with RNEA + Jacobian (the
same method as scripts/tools/plot_exp_ablation_torque_curve_nobreak.py), then we
report the peak |Mx| and |My| for the LEFT and RIGHT arm separately. Frames whose
total moment magnitude exceeds ``--max-torque`` are the numerical blow-ups you
observed (near-singular Jacobian -> pinv amplifies noise to hundreds of Nm) and
are excluded. Per depth we then print each episode's four peaks and their
max / mean / variance across rollouts, optionally emitting JSON.

Usage:
    python scripts/tools/compute_gate_torque_stats.py \
        --input-dir data/GRU-Safe-Test/gru_gated_state \
        --urdf Robot_Assets/aloha_new_description/urdf/aloha_front_tgt.urdf \
        --json safety_sweep.json
"""

import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import h5py
import numpy as np
import pinocchio as pin


# ─────────────────────────── Pinocchio helpers ─────────────────────────────

def build_pinocchio(urdf_path):
    model = pin.buildModelFromUrdf(urdf_path)
    data = model.createData()
    fl_frame_id = model.getFrameId("fl_link10_dummy")
    fr_frame_id = model.getFrameId("fr_link10_dummy")
    fl_joint_names = [f"fl_joint{i}" for i in range(1, 7)]
    fr_joint_names = [f"fr_joint{i}" for i in range(1, 7)]
    fl_q_idx = [model.joints[model.getJointId(n)].idx_q for n in fl_joint_names]
    fr_q_idx = [model.joints[model.getJointId(n)].idx_q for n in fr_joint_names]
    fl_v_idx = [model.joints[model.getJointId(n)].idx_v for n in fl_joint_names]
    fr_v_idx = [model.joints[model.getJointId(n)].idx_v for n in fr_joint_names]
    return model, data, fl_frame_id, fr_frame_id, fl_q_idx, fr_q_idx, fl_v_idx, fr_v_idx


def compute_ee_wrench(model, data, fl_id, fr_id, fl_q, fr_q, fl_v, fr_v,
                      qpos_14d, effort_14d):
    """Map recorded joint efforts to end-effector wrench (RNEA + Jacobian).

    Returns (N, 12) = [left Fx Fy Fz Mx My Mz, right Fx Fy Fz Mx My Mz] in SI.
    """
    n = qpos_14d.shape[0]
    ee_wrench = np.zeros((n, 12), dtype=np.float32)
    q_pin = pin.neutral(model)
    v_zero = np.zeros(model.nv)
    a_zero = np.zeros(model.nv)

    for t in range(n):
        for i in range(6):
            q_pin[fl_q[i]] = qpos_14d[t, i]
            q_pin[fr_q[i]] = qpos_14d[t, i + 7]
        tau = np.zeros(model.nv)
        for i in range(6):
            tau[fl_v[i]] = effort_14d[t, i]
            tau[fr_v[i]] = effort_14d[t, i + 7]
        pin.computeJointJacobians(model, data, q_pin)
        pin.updateFramePlacements(model, data)
        tau_dyn = pin.rnea(model, data, q_pin, v_zero, a_zero)
        tau_ext = tau - tau_dyn
        j_l = pin.getFrameJacobian(model, data, fl_id, pin.LOCAL_WORLD_ALIGNED)
        j_r = pin.getFrameJacobian(model, data, fr_id, pin.LOCAL_WORLD_ALIGNED)
        ee_wrench[t, 0:6] = np.linalg.pinv(j_l.T) @ tau_ext
        ee_wrench[t, 6:12] = np.linalg.pinv(j_r.T) @ tau_ext
    return ee_wrench


# ─────────────────────────── Episode parsing ───────────────────────────────

def parse_episode(filename):
    """'episode_xy.hdf5' -> (rollout_str, depth_int); y is the LAST digit."""
    stem = filename[len("episode_"):-len(".hdf5")]
    if len(stem) < 2 or not stem.isdigit():
        return None
    return stem[:-1], int(stem[-1])


COMPONENTS = ["left_mx", "left_my", "right_mx", "right_my"]


def peak_moments(src_path, model, data, fl_id, fr_id, fl_q, fr_q, fl_v, fr_v,
                 max_torque):
    """Return (peaks_dict, n_frames, n_bad) with per-arm peak |Mx|,|My|."""
    with h5py.File(src_path, "r") as f:
        qpos = np.array(f["observations/qpos"])
        effort = np.array(f["observations/effort"])

    wrench = compute_ee_wrench(
        model, data, fl_id, fr_id, fl_q, fr_q, fl_v, fr_v, qpos, effort
    )
    l_mx = np.abs(wrench[:, 3]); l_my = np.abs(wrench[:, 4]); l_mz = np.abs(wrench[:, 5])
    r_mx = np.abs(wrench[:, 9]); r_my = np.abs(wrench[:, 10]); r_mz = np.abs(wrench[:, 11])
    l_mag = np.sqrt(l_mx ** 2 + l_my ** 2 + l_mz ** 2)
    r_mag = np.sqrt(r_mx ** 2 + r_my ** 2 + r_mz ** 2)
    mag = np.maximum(l_mag, r_mag)

    valid = np.isfinite(mag) & (mag < max_torque)
    n_frames = len(mag)
    n_bad = int((~valid).sum())
    if int(valid.sum()) == 0:
        return None, n_frames, n_bad
    peaks = {
        "left_mx": float(l_mx[valid].max()),
        "left_my": float(l_my[valid].max()),
        "right_mx": float(r_mx[valid].max()),
        "right_my": float(r_my[valid].max()),
    }
    return peaks, n_frames, n_bad


# ─────────────────────────── Main ──────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Per-arm peak Mx/My, grouped by gate depth")
    parser.add_argument("--input-dir", default="data/GRU-Safe-Test/gru_gated_state",
                        help="Directory of split state HDF5s (episode_xy.hdf5)")
    parser.add_argument("--urdf", default="Robot_Assets/aloha_new_description/urdf/aloha_front_tgt.urdf")
    parser.add_argument("--max-torque", type=float, default=50.0,
                        help="Moment magnitude (Nm) above which a frame is treated as a numerical blow-up and excluded")
    parser.add_argument("--thresholds", type=float, nargs="+",
                        default=[0.006, 0.008, 0.010, 0.012, 0.014],
                        help="Gate thresholds (m) for depth indices 0,1,2,3,4")
    parser.add_argument("--json", type=str, default="", help="Optional JSON output path")
    args = parser.parse_args()

    depth_to_thr = {i: v for i, v in enumerate(args.thresholds)}

    model, data, fl_id, fr_id, fl_q, fr_q, fl_v, fr_v = build_pinocchio(args.urdf)

    files = sorted(glob.glob(os.path.join(args.input_dir, "episode_*.hdf5")))
    if not files:
        print(f"No episode_*.hdf5 found in {args.input_dir}", file=sys.stderr)
        sys.exit(1)

    episodes = []  # (depth, rollout_str, path)
    for p in files:
        fn = os.path.basename(p)
        parsed = parse_episode(fn)
        if parsed is None:
            print(f"[warn] skipping unparseable {fn}", file=sys.stderr)
            continue
        rollout, depth = parsed
        episodes.append((depth, rollout, p))

    by_depth = defaultdict(list)
    for depth, rollout, p in episodes:
        by_depth[depth].append((rollout, p))

    summary = {}  # depth -> {component: [per-episode peaks]}
    header = (f"{'depth':>5}  {'thr(m)':>7}  {'episode':>12}  "
              f"{'L-Mx':>7}  {'L-My':>7}  {'R-Mx':>7}  {'R-My':>7}  note")
    print(header)
    print("-" * len(header))

    for depth in sorted(by_depth):
        thr = depth_to_thr.get(depth)
        thr_str = f"{thr:.3f}" if thr is not None else "?"
        for rollout, p in sorted(by_depth[depth], key=lambda t: int(t[0])):
            peaks, n_frames, n_bad = peak_moments(
                p, model, data, fl_id, fr_id, fl_q, fr_q, fl_v, fr_v, args.max_torque
            )
            name = f"episode_{rollout}{depth}"
            note = ""
            if peaks is None:
                note = f"EXCLUDED (no valid frames, {n_bad}/{n_frames} bad)"
                print(f"{depth:>5}  {thr_str:>7}  {name:>12}  {'--':>7}  {'--':>7}  {'--':>7}  {'--':>7}  {note}")
                continue
            if n_bad:
                note = f"{n_bad}/{n_frames} bad frame(s) filtered"
            print(f"{depth:>5}  {thr_str:>7}  {name:>12}  "
                  f"{peaks['left_mx']:>7.3f}  {peaks['left_my']:>7.3f}  "
                  f"{peaks['right_mx']:>7.3f}  {peaks['right_my']:>7.3f}  {note}")
            for c in COMPONENTS:
                summary.setdefault(depth, {}).setdefault(c, []).append(peaks[c])

    print("-" * len(header))
    print("\n=== per-depth statistics (over non-excluded episodes) ===")
    print(f"{'depth':>5}  {'thr(m)':>7}  {'n':>3}  "
          f"{'L-Mx mean±std(max)':>20}  {'L-My mean±std(max)':>20}  "
          f"{'R-Mx mean±std(max)':>20}  {'R-My mean±std(max)':>20}")

    json_out = {"thresholds": list(args.thresholds), "depth_stats": {}}
    for depth in sorted(summary):
        thr = depth_to_thr.get(depth)
        thr_str = f"{thr:.3f}" if thr is not None else "?"
        stats = {}
        for c in COMPONENTS:
            v = np.array(summary[depth][c])
            stats[c] = {"n": int(v.size), "max": float(v.max()),
                        "mean": float(v.mean()), "var": float(v.var()),
                        "std": float(v.std())}
        json_out["depth_stats"][depth] = stats

        fmt = []
        for c in COMPONENTS:
            s = stats[c]
            fmt.append(f"{s['mean']:.2f}±{s['std']:.2f} ({s['max']:.2f})")
        print(f"{depth:>5}  {thr_str:>7}  {stats['left_mx']['n']:>3}  "
              f"{fmt[0]:>20}  {fmt[1]:>20}  {fmt[2]:>20}  {fmt[3]:>20}")

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(json_out, fh, indent=2)
        print(f"\nSaved JSON -> {args.json}")

if __name__ == "__main__":
    main()
