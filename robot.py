import mujoco as mj
import numpy as np

from assemble import TAKU


class Taku:
    source = TAKU
    cameras = ("overview", "task")
    period = 0.02
    tips = ("right_gripper_front_tip_frame", "right_gripper_rear_tip_frame")

    def __init__(self, m, side="right"):
        if side not in ("left", "right"):
            raise ValueError(side)
        self.tips = tuple(
            f"{side}_gripper_{jaw}_tip_frame" for jaw in ("front", "rear")
        )
        self.m = m
        self.s = mj.MjData(m)
        self.names = tuple(m.actuator(i).name for i in range(m.nu))
        self.home = m.key("home").ctrl.copy()
        self.arm = np.array(
            [
                i
                for i, n in enumerate(self.names)
                if n.startswith(side + "_") and "gripper" not in n
            ]
        )
        self.grip = self.names.index(side + "_gripper_joint")
        j = m.actuator_trnid[self.arm, 0]
        self.q = m.jnt_qposadr[j]
        self.v = m.jnt_dofadr[j]
        self.limits = m.jnt_range[j].T
        self.ids = [m.body(t).id for t in self.tips]
        self.jac = np.empty((6, m.nv))

    def tool(self, d):
        return d.xpos[self.ids].mean(axis=0), d.xmat[self.ids[0]].reshape(3, 3)

    def solve(self, d, start, p, R, iterations=60):
        s, m = self.s, self.m
        s.qpos[:] = d.qpos
        s.qpos[self.q] = start
        for _ in range(iterations):
            mj.mj_kinematics(m, s)
            mj.mj_comPos(m, s)
            x, A = self.tool(s)
            err = np.r_[p - x, 0.5 * np.cross(A.T, R.T).sum(axis=0)]
            if np.linalg.norm(err) < 0.0001 and np.trace(A.T @ R) > 2.9:
                break
            mj.mj_jac(m, s, self.jac[:3], self.jac[3:], x, self.ids[0])
            J = self.jac[:, self.v]
            dq = J.T @ np.linalg.solve(J @ J.T + 0.0004 * np.eye(6), err)
            s.qpos[self.q] = np.clip(
                s.qpos[self.q] + dq / max(1, np.max(abs(dq)) / 0.12), *self.limits
            )
        return s.qpos[self.q].copy()
