"""Guided spoon motion using a bounded wrench on the free steel body."""

import itertools

import mujoco as mj
import numpy as np

from tea import UP


def rotation(yaw, pitch, roll):
    c, s = np.cos(yaw), np.sin(yaw)
    u, v = np.cos(pitch), np.sin(pitch)
    a, b = np.cos(roll), np.sin(roll)
    return (
        np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        @ np.array([[u, 0, -v], [0, 1, 0], [v, 0, u]])
        @ np.array([[1, 0, 0], [0, a, -b], [0, b, a]])
    )


def guide(e, pour_back=False, *, yaw=-0.45):
    m, d = e.m, e.d
    b = d.body("teaspoon")
    c = d.body("cup").xpos.copy()
    origin = b.xpos.copy()
    yaw0 = np.arctan2(b.xmat[3], b.xmat[0])
    approach = rotation(yaw, 0, 0)[:, 0]
    deep = c - 0.014 * approach
    target = c if pour_back else c + [-0.076, 0.083, 0]
    start = origin - 0.047 * b.xmat[::3]
    poses = [
        (0, start, yaw0, 0, 0),
        (27, start + 0.167 * UP, yaw0, 0, 0),
        (60, deep + 0.106 * UP, yaw, 0.33, 0),
        (84, deep + 0.025 * UP, yaw, 0.33, 0),
        (96, deep + 0.025 * UP, yaw, 0.33, 0),
        (111, deep + 0.030 * UP, yaw, 0.26, 0),
        (133, deep + 0.089 * UP, yaw, 0, 0),
        (172, target + 0.099 * UP, yaw, 0, 0),
        (184, target + 0.099 * UP, yaw, 0, 0),
        (204, target + 0.099 * UP, yaw, 0, 0.96),
        (219, target + 0.099 * UP, yaw, 0, 0.96),
        (237, target + 0.099 * UP, yaw, 0, 0),
        (275, start + 0.15 * UP, yaw0, 0, 0),
        (304, start + 0.001 * UP, yaw0, 0, 0),
        (316, start + 0.001 * UP, yaw0, 0, 0),
    ]
    axes = np.empty(9)
    mj.mju_quat2Mat(axes, m.body_iquat[b.id])
    axes = axes.reshape(3, 3)
    inertia = (axes * m.body_inertia[b.id]) @ axes.T
    q = d.joint("free_teaspoon")
    for left, right in itertools.pairwise(poses):
        for k in range(left[0], right[0]):
            t = (k - left[0]) / (right[0] - left[0])
            t = t * t * (3 - 2 * t)
            pivot = left[1] * (1 - t) + right[1] * t
            goal = rotation(*(np.array(left[2:]) * (1 - t) + np.array(right[2:]) * t))
            pos = pivot + goal[:, 0] * 0.047
            R = b.xmat.reshape(3, 3)
            quat = np.empty(4)
            mj.mju_mat2Quat(quat, goal.ravel())
            err = np.empty(3)
            mj.mju_subQuat(err, quat, q.qpos[3:])
            accel = 858 * (pos - b.xpos) - 36 * q.qvel[:3] + 9.81 * UP
            alpha = 858 * err - 36 * q.qvel[3:]
            b.xfrc_applied[:3] = np.clip(m.body_mass[b.id] * accel, -1, 1)
            b.xfrc_applied[3:] = np.clip(R @ (inertia @ alpha), -0.02, 0.02)
            yield k
