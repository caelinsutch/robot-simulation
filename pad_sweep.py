"""Sweep an existing ring with the installed arm, using position actuators."""

import numpy as np

from arms import solve
from expert import motion
from robot import Taku


def desktop(e):
    small = e.robot == "so101"
    x, y = e.marks[1, :2] - [1.115, -0.235]
    yaw = np.arctan2(-y, -x)
    radius = 0.300 if small else np.hypot(x, y) + 0.012
    low, high = solve(
        e.robot, cloth=True, relief=0.0002 if small else -0.005, radius=radius
    )
    low[-1] = high[-1] = 0.06 if small else 0.004
    high[0] = low[0] = yaw + 0.17
    end = low.copy()
    end[0] = yaw - 0.15
    if small:
        high[0] = low[0] = -low[0]
        end[0] *= -1
    up = high.copy()
    up[0] = end[0]
    start = e.d.ctrl.copy()
    for phase, dest, ticks in [
        ("approach", high, 100),
        ("lower", low, 74),
        ("slide", end, 85),
        ("rise", up, 52),
    ]:
        for i in range(ticks):
            u = min(1, (i + 1) / (0.9 * ticks))
            yield phase, start + (dest - start) * u * u * (3 - 2 * u)
        start = dest


def mobile(e):
    m, d = e.m, e.d
    r = Taku(m)
    c, s = np.cos(-0.72), np.sin(-0.72)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    for phase, u in motion(e):
        if phase == "approach":
            break
        yield phase, u
    ctrl = d.ctrl.copy()
    ctrl[8:12] = [0.02, 0.8, -0.36, 0.22]
    begin = np.r_[e.marks[0, :2], 0.742] + [-0.006, 0, 0]
    end = begin + [-0.057, 0, -0.009]
    q = d.qpos[r.q].copy()
    for phase, target, ticks in [
        ("approach", begin + [0, 0, 0.11], 82),
        ("lower", begin, 65),
        ("slide", end, 85),
        ("rise", end + [0, 0, 0.11], 52),
    ]:
        point = begin if phase == "slide" else r.tool(d)[0]
        initial = q.copy()
        for i in range(ticks):
            t = min(1, (i + 1) / (0.85 * ticks))
            f = t * t * (3 - 2 * t)
            if phase == "approach":
                goal = r.solve(d, [-0.7, -0.4, 0, -1.4, 0, 0.8, 0], target, R)
                q = initial * (1 - f) + goal * f
            else:
                q = r.solve(d, q, point * (1 - f) + target * f, R, 6)
            u = ctrl.copy()
            u[r.arm] = q + d.qfrc_bias[r.v] / m.actuator_gainprm[r.arm, 0]
            u[r.grip] = 0.006
            u[8:12] += d.qfrc_bias[14:18] / m.actuator_gainprm[8:12, 0]
            yield phase, u


def closeup(c, e):
    desktop_arm = e.robot != "taku"
    c.sensor = None
    c.target = np.r_[e.marks[int(desktop_arm), :2], 0.749]
    c.eye = c.target + (
        [0.21, 0.142, 0.182] if desktop_arm else [0.145, 0.234, 0.169]
    )
    c.mm = 44


def check(e):
    from pathlib import Path

    import glfw
    import mujoco as mj

    from realtime import Camera, Renderer, snapshot, window

    out = Path("outputs/pads")
    out.mkdir(parents=True, exist_ok=True)
    e.reset(seed=3, options={"mess": "busy", "layout": 7})
    robot = e.robot
    d, m = e.d, e.m
    feet = e.tea.feet
    pads = feet.pads
    index = int(robot != "taku")
    top = m.geom("worktop").id
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1200, 800))
        frame = ctx.simple_framebuffer(r.size)
        wrist = ctx.simple_framebuffer((640, 480))

        def photo(name):
            c = Camera()
            closeup(c, e)
            r.draw(c, frame)
            snapshot(frame, out / f"{robot}-sweep-{name}.png")
            if name == "contact":
                c.sensor = "wrist"
                r.draw(c, wrist, reuse_shadows=True)
                snapshot(wrist, out / f"{robot}-sweep-wrist.png")
            assert ctx.error == "GL_NO_ERROR"

        contact = False
        seen = 0
        samples = []
        wrench = np.empty(6)
        for i, (phase, u) in enumerate((mobile if not index else desktop)(e)):
            e.step(e.normalize(u))
            load = 0.0
            for k in np.flatnonzero(
                (d.contact.geom == top).any(axis=1)
                & pads.pad[d.contact.geom].any(axis=1)
            ):
                mj.mj_contactForce(m, d, int(k), wrench)
                load += wrench[0]
            change = float(pads.trail[index].sum())
            samples.append(
                [i, load, change, *d.geom_xpos[e.fabrics.pinch.tips[0]].ravel()]
            )
            if i % 20 == 0:
                print(
                    i,
                    phase,
                    round(load, 3),
                    round(change, 4),
                    d.geom_xpos[e.fabrics.pinch.tips[0]].round(4).ravel(),
                    flush=True,
                )
            if phase == "approach":
                assert change == 0
            if phase == "lower" and not seen:
                photo("before")
                seen = 1
            if phase == "slide" and load > 0.01 and change > 0.01 and not contact:
                photo("contact")
                contact = True
        photo("after")
        np.savetxt(
            out / f"{robot}-sweep.csv",
            samples,
            delimiter=",",
            header="tick,normal_N,trail,ax,ay,az,bx,by,bz",
        )
        a = np.asarray(samples)
        print(
            robot,
            "peak force, contact ticks, final trail",
            a[:, 1].max(),
            (a[:, 1] > 0.01).sum(),
            a[-1, 2],
            flush=True,
        )
        assert contact and a[-1, 2] > 0.01 and a[-1, 1] == 0
        assert not pads.trail[np.arange(4) != index].any()
        assert not d.warning.number.any()
    finally:
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    import sys

    from run import Apartment

    with Apartment(look_at_table=True, robot=sys.argv[1]) as env:
        check(env)
