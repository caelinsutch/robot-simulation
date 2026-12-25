import numpy as np

from robot import Taku
from run import Apartment


def motion(e, cloth=False):
    d, m = e.d, e.m
    r = Taku(m)
    pick = d.joint("object_pose").qpos[:3].copy() + [0.009, 0, -0.014]
    place = e.goal + [-0.015, -0.05, 0.005]
    if cloth:
        pick = np.array([0.7, -0.291, 0.741])
        if e.bench_pillow:
            pick[2] += 0.065 if e.flat else 0.081
        place = pick + [
            0.11,
            0.018,
            0.041 if e.flat else 0.019 if e.bench_pillow else 0.076,
        ]
    closed = 0.0006 if cloth else 0.0246
    c, s = np.cos(-0.72), np.sin(-0.72)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    ctrl = e.d.ctrl.copy()
    q = np.zeros(7)
    for stage, N, target, g in [
        ("extend", 55, [0, -1.5, 0, 0, 0, 0, 0], 0.0345),
        ("raise", 85, [-0.75, -1.45, 0, -1.35, 0, 0.7, 0], 0.0345),
        ("approach", 80, pick + [0, 0, 0.115], 0.0345),
        ("lower", 60, pick, 0.0345),
        ("close", 32, pick, closed),
        ("lift", 55, pick + [0, 0, 0.12], closed),
        ("transfer", 90, place + [0, 0, 0.08], closed),
        ("place", 45, place, closed),
        ("release", 25, place, 0.0345),
        ("retract", 40, place + [0, 0, 0.09], 0.0345),
    ]:
        opening = ctrl[r.grip].copy()
        initial = q.copy()
        point = r.tool(d)[0]
        for i in range(N):
            f = min(1, (i + 1) / (0.8 * N))
            f = f * f * (3 - 2 * f)
            if stage in ("raise", "extend"):
                if stage == "raise":
                    ctrl[8:12] = (
                        r.home[8:12] * (1 - f) + np.array([0.02, 0.8, -0.36, 0.22]) * f
                    )
                q = initial * (1 - f) + np.array(target) * f
            elif stage == "approach":
                end = r.solve(d, [-0.7, -0.4, 0, -1.4, 0, 0.8, 0], target, R)
                q = initial * (1 - f) + end * f
            else:
                q = r.solve(d, q, point * (1 - f) + target * f, R, 5)
            ctrl[r.arm] = q + d.qfrc_bias[r.v] / m.actuator_gainprm[r.arm, 0]
            ctrl[r.grip] = (
                opening + f * (g - opening)
                if not cloth and stage in ("close", "release")
                else g
            )
            u = ctrl.copy()
            u[8:12] += d.qfrc_bias[14:18] / m.actuator_gainprm[8:12, 0]
            yield stage, u


if __name__ == "__main__":
    e = Apartment()
    e.reset(seed=3)
    r = Taku(e.m)
    d, m = e.d, e.m
    for i, (stage, u) in enumerate(motion(e)):
        _, _, done, _, info = e.step(e.normalize(u))
        if i % 15 == 0:
            pairs = {
                (m.geom(c.geom1).name, m.geom(c.geom2).name)
                for c in d.contact
                if "apt_floor" != m.geom(c.geom1).name
                and "left_gripper" not in m.geom(c.geom1).name
            }
            print(
                i,
                stage,
                r.tool(d)[0].round(3),
                d.joint("object_pose").qpos[:3].round(3),
                d.qpos[15:19].round(2),
                pairs,
            )
        if done:
            print(info)
            break
