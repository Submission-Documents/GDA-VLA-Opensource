"""Shared Cartesian gate for learned, scripted and direct Cobot commands."""

import numpy as np
import pinocchio as pin

from examples.aloha_real.joint_feedback import GateRejected


def build_pinocchio(urdf_path):
    """Build full + reduced Pinocchio models for FK and IK."""
    model = pin.buildModelFromUrdf(urdf_path)
    data = model.createData()

    fl_frame_id = model.getFrameId("fl_link10_dummy")
    fr_frame_id = model.getFrameId("fr_link10_dummy")

    fl_joint_names = [f"fl_joint{i}" for i in range(1, 7)]
    fr_joint_names = [f"fr_joint{i}" for i in range(1, 7)]
    fl_q_idx = [model.joints[model.getJointId(n)].idx_q for n in fl_joint_names]
    fr_q_idx = [model.joints[model.getJointId(n)].idx_q for n in fr_joint_names]

    arm_ids = [model.getJointId(f"fl_joint{i}") for i in range(1, 7)] + \
              [model.getJointId(f"fr_joint{i}") for i in range(1, 7)]
    lock_ids = [i for i in range(1, model.njoints) if i not in arm_ids]
    reduced_model = pin.buildReducedModel(model, lock_ids, np.zeros(model.nq))
    reduced_data = reduced_model.createData()

    return model, data, reduced_model, reduced_data, \
           fl_frame_id, fr_frame_id, fl_q_idx, fr_q_idx


def fk_one(model, data, fl_id, fr_id, q_full):
    pin.forwardKinematics(model, data, q_full)
    pin.updateFramePlacements(model, data)
    return data.oMf[fl_id].translation.copy(), data.oMf[fr_id].translation.copy()


def solve_ik(model_red, data_red, fl_id, fr_id, q_init, target_fl, target_fr, *, eps=1e-4):
    q = q_init.copy()
    iters, damp = 50, 1e-6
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


def to_full_q(twelve_dim_q, fl_q_idx, fr_q_idx, model):
    qf = np.zeros(model.nq)
    for i, idx in enumerate(fl_q_idx):
        qf[idx] = twelve_dim_q[i]
    for i, idx in enumerate(fr_q_idx):
        qf[idx] = twelve_dim_q[i + 6]
    return qf


def strip_gripper(x14):
    return np.concatenate([x14[0:6], x14[7:13]])


class PlanarGate:
    """Apply the same per-arm XY limit after any controller-specific correction."""

    def __init__(self, urdf_path, threshold=0.01):
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("Gate threshold must be a positive finite distance in meters.")
        self.threshold = threshold
        (
            self.model, self.data, self.reduced_model, self.reduced_data,
            self.left_frame, self.right_frame, self.left_indices, self.right_indices,
        ) = build_pinocchio(urdf_path)
        self.reduced_left_frame = self.reduced_model.getFrameId("fl_link10_dummy")
        self.reduced_right_frame = self.reduced_model.getFrameId("fr_link10_dummy")
        self.event_count = 0

    def positions(self, arm_joints):
        q = to_full_q(arm_joints, self.left_indices, self.right_indices, self.model)
        positions = fk_one(self.model, self.data, self.left_frame, self.right_frame, q)
        if not np.isfinite(positions).all():
            raise GateRejected("non-finite forward kinematics")
        return positions

    def _solve(self, action, left_target, right_target, *, eps=1e-4):
        joints = solve_ik(
            self.reduced_model, self.reduced_data,
            self.reduced_left_frame, self.reduced_right_frame,
            strip_gripper(action), left_target, right_target, eps=eps,
        )
        if np.shape(joints) != (12,) or not np.isfinite(joints).all():
            raise GateRejected("invalid inverse kinematics result")
        result = np.array(action, dtype=np.float64, copy=True)
        result[:6] = joints[:6]
        result[7:13] = joints[6:]
        return result

    def apply_closure(self, action, delta):
        """Apply the scripted Y offset before limiting the whole command."""
        if delta <= 0:
            return action
        left, right = self.positions(strip_gripper(action))
        left[1] -= delta
        right[1] += delta
        return self._solve(action, left, right)

    def apply_live(self, action, feedback):
        """Check the measured pose at gate entry and refresh after the IK solve."""
        return self.apply(action, feedback.read(), refresh_feedback=feedback.read)

    def apply(self, action, measured_joints, *, refresh_feedback=None):
        """Return the gated 14-channel command and pre-clip displacements."""
        diag = {"clipped": False, "disp_l": 0.0, "disp_r": 0.0}
        if np.shape(measured_joints) != (12,) or not np.isfinite(measured_joints).all():
            raise GateRejected("expected twelve finite measured arm joints")
        if np.shape(action) != (14,) or not np.isfinite(action).all():
            raise GateRejected("expected fourteen finite command channels")

        current = self.positions(measured_joints)
        targets = self.positions(strip_gripper(action))
        for key, position, target in zip(("disp_l", "disp_r"), current, targets):
            displacement = target[:2] - position[:2]
            distance = float(np.linalg.norm(displacement))
            if not np.isfinite(distance):
                raise GateRejected("invalid planar displacement")
            diag[key] = distance
            if distance > self.threshold:
                # Aim one micrometer inside the limit to absorb solver rounding.
                radius = max(0.0, self.threshold - 1e-6)
                target[:2] = position[:2] + displacement * (radius / distance)
                diag["clipped"] = True

        if not diag["clipped"]:
            return action, diag
        result = self._solve(action, *targets, eps=1e-7)
        # Re-evaluate both arms on the full model using the actual output joints.
        achieved = self.positions(strip_gripper(result))
        self._verify(current, achieved)
        if refresh_feedback is not None:
            latest = refresh_feedback()
            if not np.array_equal(latest, measured_joints):
                self._verify(self.positions(latest), achieved)
        self.event_count += 1
        return result, diag

    def _verify(self, measured, achieved):
        for position, final in zip(measured, achieved):
            distance = np.linalg.norm(final[:2] - position[:2])
            if not np.isfinite(distance) or distance > self.threshold:
                raise GateRejected("post-IK XY displacement exceeds the gate threshold")

    def monitor_state(self, nominal, final, diag):
        """Report the actual change in commanded closure including clipping."""
        left, right = self.positions(strip_gripper(nominal))
        final_left, final_right = self.positions(strip_gripper(final))
        closure = 0.5 * ((left[1] - final_left[1]) + (final_right[1] - right[1]))
        return [
            float(diag["clipped"]), float(closure), float(self.event_count),
            diag["disp_l"], diag["disp_r"],
        ]
