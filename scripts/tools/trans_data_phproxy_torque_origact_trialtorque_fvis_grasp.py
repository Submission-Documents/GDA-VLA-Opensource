#!/usr/bin/env python3
# -- coding: UTF-8
"""
Merged data conversion script combining phproxy and torque proxy.

This script:
  (a) Reads ALL original data from raw HDF5 (qpos, actions, effort, cam_high, etc.).
  (b) Computes end-effector xyz positions from qpos and actions via Pinocchio FK.
  (c) Finds shared upward regions and generates subtask labels (6-dim).
  (d) Applies IK modification to qpos/actions in shared regions (Y-displacement).
  (e) Computes 200-dim penetration: sliding-window Y-positions (50-step).
      Layout: [qpos_left_y(50), qpos_right_y(50), action_left_y(50), action_right_y(50)]
  (f) Computes ee_z (N, 2): left/right EE Z from qpos FK.
  (g) Computes ee_wrench (N, 12): left(6) + right(6) via Jacobian pseudo-inverse
      with RNEA gravity/coriolis compensation.
  (h) Saves ALL original data + ALL computed data to a single output HDF5.

Usage:
    python scripts/tools/trans_data_phproxy_torque.py \
        --input_dir data/box \
        --output_dir box_phproxy_torque \
        --urdf Robot_Assets/aloha_new_description/urdf/aloha_front_tgt.urdf \
        --start_ep 80 --end_ep 160
"""

import os
import h5py
import numpy as np
import pinocchio as pin
import argparse
from scipy.signal import find_peaks, savgol_filter


# ─────────────────────────── Pinocchio helpers ───────────────────────────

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

    # Build reduced model for IK
    arm_ids = [model.getJointId(f"fl_joint{i}") for i in range(1, 7)] + \
              [model.getJointId(f"fr_joint{i}") for i in range(1, 7)]
    lock_ids = [i for i in range(1, model.njoints) if i not in arm_ids]
    reduced_model = pin.buildReducedModel(model, lock_ids, np.zeros(model.nq))
    reduced_data = reduced_model.createData()

    return model, data, reduced_model, reduced_data, \
           fl_frame_id, fr_frame_id, fl_q_idx, fr_q_idx, fl_v_idx, fr_v_idx


def fk_one(model, data, fl_id, fr_id, q_full):
    pin.forwardKinematics(model, data, q_full)
    pin.updateFramePlacements(model, data)
    return data.oMf[fl_id].translation.copy(), data.oMf[fr_id].translation.copy()


def solve_ik(model_red, data_red, fl_id, fr_id, q_init, target_fl, target_fr):
    q = q_init.copy()
    eps, iters, damp = 1e-4, 50, 1e-6
    for _ in range(iters):
        pin.forwardKinematics(model_red, data_red, q)
        pin.updateFramePlacements(model_red, data_red)
        err_l = target_fl - data_red.oMf[fl_id].translation
        err_r = target_fr - data_red.oMf[fr_id].translation
        err = np.hstack([err_l, err_r])
        if np.linalg.norm(err) < eps:
            break
        J_l = pin.computeFrameJacobian(model_red, data_red, q, fl_id, pin.LOCAL_WORLD_ALIGNED)[:3]
        J_r = pin.computeFrameJacobian(model_red, data_red, q, fr_id, pin.LOCAL_WORLD_ALIGNED)[:3]
        J = np.vstack([J_l, J_r])
        v = np.linalg.solve(J.T @ J + damp * np.eye(model_red.nv), J.T @ err)
        q = pin.integrate(model_red, q, v)
    return q


# ──────────────────── Main processing per episode ────────────────────────

def process_episode(args, episode_num, output_idx_num):
    # 1. Load Pinocchio models
    model, data, red_model, red_data, fl_id, fr_id, \
        fl_q, fr_q, fl_v, fr_v = build_pinocchio(args.urdf)

    # 2. Load raw data
    input_file = os.path.join(args.input_dir, f'episode_{episode_num}.hdf5')
    with h5py.File(input_file, 'r') as f:
        qpos_14d = np.array(f['observations']['qpos'])               # (N, 14)
        actions_14d = np.array(f['action'])                          # (N, 14)
        effort_14d = np.array(f['observations']['effort'])           # (N, 14)
        cam_high = np.array(f['observations']['images']['cam_high']) # (N, H, W, 3)

    N = qpos_14d.shape[0]

    # Convert to 12-dim (drop gripper indices 6, 13)
    qpos_12d = np.hstack([qpos_14d[:, 0:6], qpos_14d[:, 7:13]])
    actions_12d = np.hstack([actions_14d[:, 0:6], actions_14d[:, 7:13]])

    def to_full_q(twelve_dim_q):
        qf = np.zeros(model.nq)
        for i, idx in enumerate(fl_q):
            qf[idx] = twelve_dim_q[i]
        for i, idx in enumerate(fr_q):
            qf[idx] = twelve_dim_q[i + 6]
        return qf

    def fk(twelve_dim_q):
        return fk_one(model, data, fl_id, fr_id, to_full_q(twelve_dim_q))

    # 3. FK: EE positions from qpos and actions
    fl_pos, fr_pos, fl_act, fr_act = [], [], [], []
    for t in range(N):
        pl, pr = fk(qpos_12d[t]);  fl_pos.append(pl);   fr_pos.append(pr)
        al, ar = fk(actions_12d[t]); fl_act.append(al);   fr_act.append(ar)

    fl_pos = np.array(fl_pos)  # (N, 3)
    fr_pos = np.array(fr_pos)  # (N, 3)
    fl_act = np.array(fl_act)  # (N, 3)
    fr_act = np.array(fr_act)  # (N, 3)

    ee_z = np.column_stack([fl_pos[:, 2], fr_pos[:, 2]])  # (N, 2)

    # 4. Find shared upward regions (for subtask label)

    peaks_l, _ = find_peaks(savgol_filter(fl_pos[:, 0], 15, 3), distance=15, prominence=0.01)
    peaks_r, _ = find_peaks(savgol_filter(fr_pos[:, 0], 15, 3), distance=15, prominence=0.01)

    def get_backward_regions(x_data, peaks):
        regions = []
        for p in peaks:
            s = p
            while s < (len(x_data)) - 1 and x_data[s + 1] < (x_data[s] + 0.001):
                s += 1
            regions.append((p, s))
        return regions

    reg_l = get_backward_regions(savgol_filter(fl_pos[:, 0], 15, 3), peaks_l)
    reg_r = get_backward_regions(savgol_filter(fr_pos[:, 0], 15, 3), peaks_r)


    shared_regions = []
    for sl, el in reg_l:
        for sr, er in reg_r:
            sm, em = max(sl, sr), min(el, er)
            if sm < em:
                shared_regions.append((sm, em))

    # 5. IK modification in shared regions
    new_qpos = qpos_12d.copy()
    new_actions = actions_12d.copy()

    for i, (start, end) in enumerate(shared_regions[:3]):
        displacement = (i + 1) * 0.003
        for t in range(start, end + 1):
            for data_ref, output_ref in [(qpos_12d, new_qpos), (actions_12d, new_actions)]:
                pl, pr = fk(data_ref[t])
                pl[1] -= displacement
                pr[1] += displacement
                res_q = solve_ik(red_model, red_data, fl_id, fr_id, data_ref[t], pl, pr)
                output_ref[t] = res_q

    # 6. Subtask label (6-dim)   Free Space, Operating, Accomplish
    task_label = np.zeros([N, 6])
    if episode_num > 80:
        raise NotImplementedError
    elif 0 <= episode_num < 40:
        if len(shared_regions) > 1:
            s0, e0 = shared_regions[0]; s1, e1 = shared_regions[1]
            task_label[:, 0] = 1
            task_label[s0:e0, 0] = 0
            task_label[s0:e0, 1] = 1
            task_label[s1:e1, 0] = 0
            task_label[s1:e1, 1] = 1
            for k in range(s1, e1):
                task_label[k, 2] = (k - s1) / (e1 - s1)
            task_label[e1:, 2] = 1 # added mod
    elif 40 <= episode_num < 80:
        if len(shared_regions) > 2:
            s0, e0 = shared_regions[0]; s1, e1 = shared_regions[1]; s2, e2 = shared_regions[2]
            task_label[:, 0] = 1
            task_label[s0:e0, 0] = 0
            task_label[s0:e0, 1] = 1
            task_label[s1:e1, 0] = 0
            task_label[s1:e1, 1] = 1
            task_label[s2:e2, 0] = 0
            task_label[s2:e2, 1] = 1
            for k in range(s2, e2):
                task_label[k, 2] = (k - s2) / (e2 - s2)
            task_label[e2:, 2] = 1  # added mod

    in_shared = np.zeros(N, dtype=bool)
    for s, e in shared_regions:
        in_shared[s:e] = True
    task_label[~in_shared, 5] = 1
    task_label[in_shared, 5] = 0

    # 7. 200-dim penetration (using IK-modified EE positions)
    fl_pos_new, fr_pos_new, fl_act_new, fr_act_new = [], [], [], []
    for t in range(N):
        pl, pr = fk(new_qpos[t]);   fl_pos_new.append(pl);   fr_pos_new.append(pr)
        al, ar = fk(new_actions[t]); fl_act_new.append(al);   fr_act_new.append(ar)
    fl_pos_new = np.array(fl_pos_new)
    fr_pos_new = np.array(fr_pos_new)
    fl_act_new = np.array(fl_act_new)
    fr_act_new = np.array(fr_act_new)

    WINDOW = 50
    penetration = np.zeros((N, 200), dtype=np.float32)
    for t in range(N):
        for w in range(WINDOW):
            idx = max(0, t - (WINDOW - 1 - w))
            qpos_y_left = fl_pos[idx, 1]
            qpos_y_right = fr_pos[idx, 1]
            penetration[t, w] = qpos_y_left
            penetration[t, w + 50] = qpos_y_right
            penetration[t, w + 100] = fl_act_new[idx, 1]
            penetration[t, w + 150] = fr_act_new[idx, 1]

    # 8. EE wrench via torque proxy (RNEA compensation)
    compensate = not args.raw_tau
    ee_wrench = np.zeros((N, 12), dtype=np.float32)  # [left_6d, right_6d]
    q_pin = pin.neutral(model)
    v_zero = np.zeros(model.nv)
    a_zero = np.zeros(model.nv)

    for t in range(N):
        # Fill full joint-space vectors
        for i in range(6):
            q_pin[fl_q[i]] = qpos_14d[t, i]
            q_pin[fr_q[i]] = qpos_14d[t, i + 7]

        tau = np.zeros(model.nv)
        for i in range(6):
            tau[fl_v[i]] = effort_14d[t, i]
            tau[fr_v[i]] = effort_14d[t, i + 7]

        pin.computeJointJacobians(model, data, q_pin)
        pin.updateFramePlacements(model, data)

        if compensate:
            tau_dyn = pin.rnea(model, data, q_pin, v_zero, a_zero)
            tau_ext = tau - tau_dyn
        else:
            tau_ext = tau

        J_l = pin.getFrameJacobian(model, data, fl_id, pin.LOCAL_WORLD_ALIGNED)
        J_r = pin.getFrameJacobian(model, data, fr_id, pin.LOCAL_WORLD_ALIGNED)
        wl = np.linalg.pinv(J_l.T) @ tau_ext
        wr = np.linalg.pinv(J_r.T) @ tau_ext
        ee_wrench[t, 0:6] = wl
        ee_wrench[t, 6:12] = wr

    # 9. Save output HDF5 (all original + all computed)
    output_dir = args.output_dir
    output_path = os.path.join(output_dir, f'episode_{output_idx_num}.hdf5')
    os.makedirs(output_dir, exist_ok=True)

    with h5py.File(output_path, 'w') as h5w:
        obs = h5w.create_group('observations')
        imgs = obs.create_group('images')
        imgs.create_dataset('cam_high', data=cam_high)

        obs.create_dataset('qpos', data=qpos_14d)
        obs.create_dataset('state', data=qpos_14d)         # synonymous with qpos
        obs.create_dataset('effort', data=effort_14d)       # original effort
        obs.create_dataset('ee_wrench', data=ee_wrench)     # (N, 12) computed

        h5w.create_dataset('actions', data=actions_12d)     # (N, 12) IK-modified
        h5w.create_dataset('subtask_label', data=task_label) # (N, 3)  Free Space, Operating, Accomplish
        h5w.create_dataset('penetration', data=penetration) # (N, 200)
        h5w.create_dataset('ee_z', data=ee_z)               # (N, 2)

    print(f"Episode {episode_num}: {len(shared_regions)} shared_regions. detail:{shared_regions}" 
          f"Saved to episode_{output_idx_num}.hdf5")


# ─────────────────────────── Entry point ─────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Merged phproxy + torque proxy data conversion")
    parser.add_argument('--input_dir', type=str, default='data/box_grasp_trial_torque_fvis',
                        help='Input directory with raw episode_*.hdf5 files')
    parser.add_argument('--output_dir', type=str, default='data/box_trialtorque_grasp_fvis_processed',
                        help='Output sub-directory under data/')
    parser.add_argument('--urdf', type=str,
                        default='Robot_Assets/aloha_new_description/urdf/aloha_front_tgt.urdf')
    parser.add_argument('--start_ep', type=int, default=0)
    parser.add_argument('--end_ep', type=int, default=80,
                        help='End episode (exclusive)')
    parser.add_argument('--raw_tau', action='store_true',
                        help='Disable RNEA gravity/coriolis compensation')
    args = parser.parse_args()

    for ep in range(args.start_ep, args.end_ep):
        process_episode(args, ep, ep)
