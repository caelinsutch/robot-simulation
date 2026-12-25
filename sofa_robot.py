"""Two-arm cushion handling with Taku's actuators."""

import mujoco as mj
import numpy as np

from robot import Taku


def handles(e):
    return [Taku(e.m, side) for side in ("right", "left")]


def target(hand, point, pitch=-1.45, yaw=0.04):
    x, y, z, width = point
    c, s = np.cos(pitch), np.sin(pitch)
    a, b = np.cos(yaw), np.sin(yaw) * hand
    R = np.array([[-a, b, 0], [-b, -a, 0], [0, 0, 1]]) @ [
        [c, 0, s],
        [0, 1, 0],
        [-s, 0, c],
    ]
    return [x, y + hand * width, z], R


def ready(e):
    d, m = e.d, e.m
    d.qpos[:7] = [-1.81, 0.34, 0, 0, 0, 0, 1]
    d.qpos[15:19] = [0, 0.83, 0.25, 0]
    d.ctrl[8:12] = d.qpos[15:19]
    mj.mj_forward(m, d)
    for hand, r in zip((1, -1), handles(e)):
        q = r.solve(d, [-0.65, -0.32 * hand, 0, -1.5, 0, 0.6, 0], *target(hand, START))
        d.qpos[r.q] = d.ctrl[r.arm] = q
        d.ctrl[r.grip] = 0
    mj.mj_forward(m, d)


START = (-2.43, 0.34, 0.8, 0.258)


def carry(e, width=0.165, depth=-2.755, height=0.7, draw=0.115):
    arms = handles(e)
    d, m = e.d, e.m
    u = d.ctrl.copy()
    qs = [d.qpos[r.q].copy() for r in arms]
    start = np.array(START)
    for stage, ticks, end in [
        ("settle", 40, START),
        ("reach", 85, (depth, 0.32, height, 0.20)),
        ("press", 60, (depth, 0.32, height, width)),
        ("lift", 85, (depth + draw, 0.34, height + 0.155, width)),
        ("hold", 35, (depth + draw, 0.34, height + 0.155, width)),
        ("move", 70, (depth + draw, 0.278, height + 0.155, width)),
        ("lower", 75, (depth + draw, 0.278, height + 0.075, width)),
        ("release", 55, (depth + draw, 0.278, height + 0.075, 0.245)),
        ("return", 75, START),
    ]:
        for t in range(ticks):
            f = min(1, (t + 1) / (0.86 * ticks))
            point = start + (end - start) * f * f * (3 - 2 * f)
            # Keep the wrists straight through the gap. Turn inward as the
            # pillow rises, unwinding again as the arms open.
            lift = np.clip((point[2] - height) / 0.125, 0, 1)
            squeeze = np.clip((0.2 - point[3]) / 0.035, 0, 1)
            yaw = 0.04 + (0.29 - 0.04) * lift * squeeze
            for k, r in enumerate(arms):
                q = qs[k] = r.solve(
                    d, qs[k], *target(1 - 2 * k, point, yaw=yaw), iterations=5
                )
                u[r.arm] = q + d.qfrc_bias[r.v] / m.actuator_gainprm[r.arm, 0]
            u[8:12] = [0, 0.83, 0.25, 0] + d.qfrc_bias[14:18] / m.actuator_gainprm[
                8:12, 0
            ]
            u[4:8] = np.clip((d.qpos[0] + 1.81) * 100, -5, 5)
            yield stage, u.copy()
        start = np.array(end)


class SofaTransfer:
    """Measure actual bilateral contact, independent suspension and release."""

    def __init__(self, env):
        self.piece = env.fabrics.items["pillow1"]
        self.neighbor = env.fabrics.items["pillow2"]
        self.start = env.d.xpos[self.piece.body].copy()
        self.held = self.steps = self.airborne = self.longest = 0
        self.peak = 0.0
        self.assisted = False
        m = env.m
        self.sides = {}
        for side in ("left", "right"):
            for link in ("wrist_roll_link", "gripper_front_link", "gripper_rear_link"):
                self.sides[m.body(side + "_" + link).id] = side
        self.seats = {i for i in range(m.nbody) if m.body(i).name.startswith("seat")}

    def score(self, e):
        m, d = e.m, e.d
        p = self.piece
        self.steps += 1
        loads = {"left": np.zeros(3), "right": np.zeros(3)}
        external = False
        seated = False
        touching = False
        wrench = np.zeros(6)
        bodies = m.geom_bodyid[d.contact.geom]
        neighbor = np.isin(bodies, self.neighbor.cells)
        robot = (bodies > 0) & (bodies < m.geom_bodyid[e.block])
        brush = 0.0
        for i in np.flatnonzero((neighbor & robot[:, ::-1]).any(axis=1)):
            mj.mj_contactForce(m, d, i, wrench)
            brush += wrench[0]
        is_fill = np.isin(bodies, p.cells)
        for i in np.flatnonzero(is_fill[:, 0] ^ is_fill[:, 1]):
            second = int(is_fill[i, 0])
            body = bodies[i, second]
            mj.mj_contactForce(m, d, i, wrench)
            if wrench[0] <= 0:
                continue
            # Contact frames point from geom 0 toward geom 1.
            force = wrench[:3] @ d.contact[i].frame.reshape(3, 3)
            if body in self.sides:
                loads[self.sides[body]] += -force if second else force
            else:
                external = True
            seated |= body in self.seats
            touching |= 0 < body < m.geom_bodyid[e.block]
        self.assisted |= p.grab >= 0 or e.fabrics.pinch.piece is not None
        low = min(float(p.p[:, 2].min()), p.filling_bottom(d))
        clearance = low - 0.55
        both = loads["right"][1] < -1 and loads["left"][1] > 1
        suspended = bool(
            both and not external and clearance > 0.025 and not self.assisted
        )
        self.airborne = self.airborne + 1 if suspended else 0
        self.longest = max(self.longest, self.airborne)
        if suspended:
            self.peak = max(self.peak, clearance)
        travel = np.linalg.norm(d.xpos[p.body, :2] - self.start[:2])
        error = np.linalg.norm(d.xpos[p.body, :2] - e.goal[:2])
        resting = (
            seated
            and not touching
            and np.linalg.norm(d.joint("free_pillow1").qvel) < 0.05
        )
        self.held = (
            self.held + 1 if resting and self.longest >= 30 and error < 0.03 else 0
        )
        success = self.held >= 25 and not self.assisted
        info = {
            "task": "sofa_transfer",
            "placement_error": float(error),
            "neighbor_force": float(brush),
            "success": success,
            "grasp": bool(both),
            "suspended": suspended,
            "peak": float(self.peak),
            "travel": float(travel),
            "air_ticks": self.longest,
            "clearance": float(clearance),
            "right_z": float(loads["right"][2]),
            "left_z": float(loads["left"][2]),
            "assisted": self.assisted,
            "released": bool(seated and not touching),
        }
        return float(success), False, self.steps >= 750, info
