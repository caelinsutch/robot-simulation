"""Drop a medicine ball onto the right seat, lift it by force and release."""

import mujoco
import numpy as np

from furnishing import BALL_MASS


def drop(e):
    weight = e.d.joint("free_weight")
    target = np.array([-2.38, 0.64, 0.965])
    weight.qpos[:3] = target
    mujoco.mj_forward(e.m, e.d)
    u = e.d.ctrl.copy()
    force = e.d.body("weight").xfrc_applied
    for tick in range(300):
        force[:] = 0
        if 85 <= tick % 150 < 150:
            force[:3] = BALL_MASS * (
                85 * (target - weight.qpos[:3]) - 17 * weight.qvel[:3] + [0, 0, 9.81]
            )
        yield "drop", u
    force[:] = 0


def compress(e, load=BALL_MASS):
    """Guide the ball laterally, loading the filling with an optional vertical counterweight."""
    weight = e.d.joint("free_weight")
    axis = np.array([-2.70, -1.327])
    weight.qpos[:3] = [*axis, 1.126]
    mujoco.mj_forward(e.m, e.d)
    u = e.d.ctrl.copy()
    force = e.d.body("weight").xfrc_applied
    for tick in range(150):
        force[:2] = BALL_MASS * (340 * (axis - weight.qpos[:2]) - 33 * weight.qvel[:2])
        force[2] = (BALL_MASS - load) * 9.81
        if tick > 65:
            force[2] = BALL_MASS * (
                100 * (1.4 - weight.qpos[2]) - 19 * weight.qvel[2] + 9.81
            )
        yield "compression", u
    force[:] = 0
