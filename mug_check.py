"""Check loads against gravity and an independent upright volume integral."""

import mujoco as mj
import numpy as np

from mug_load import moments
from run import Apartment


def check(e):
    m, d = e.m, e.d
    for serving in (1, 0.5, 0, 1):
        e.reset(seed=3, options={"serving": serving})
        for cup in e.tea.cups:
            name = cup.name
            i = m.body(name).id
            j = d.joint("free_" + name)
            j.qpos[2] += 0.25
            j.qpos[3:] = [1, 0, 0, 0]
            mj.mj_forward(m, d)
            z = np.linspace(0.25, 1.73, 1001)
            expected = 0.397 + 1000 * serving * np.pi * cup.r**3 * np.trapezoid(
                (0.87 + 0.04 * (z - 0.25) / 1.83) ** 2, z
            )
            np.testing.assert_allclose(m.body_subtreemass[i], expected)
            np.testing.assert_allclose(j.qacc[:3], m.opt.gravity, atol=1e-9)
            support = -expected * m.opt.gravity
            point = d.xpos[i] + [0, -1.624 * cup.r, 0]
            torque = np.cross(d.xipos[i] - point, support)
            mj.mj_applyFT(m, d, support, torque, point, i, d.qfrc_applied)
            mj.mj_forward(m, d)
            np.testing.assert_allclose(j.qacc, 0, atol=1e-6)
            print(
                name,
                serving,
                round(expected * 1000, 2),
                "g",
                round(support[2], 3),
                "N",
                round(torque[0], 4),
                "Nm",
                flush=True,
            )
    # A vertical cut through the axis leaves a half disk at every height.
    com, cov = moments(0, np.array([1.0, 0.0, 0.0]), 1)
    r = np.linspace(0.87, 0.91, 10001)
    np.testing.assert_allclose(
        com[0], -4 / (3 * np.pi) * np.mean(r**3) / np.mean(r**2), rtol=1e-6
    )
    np.testing.assert_allclose(cov[0, 0] + com[0] ** 2, cov[1, 1])
    e.reset(seed=3)
    action = e.normalize(d.ctrl)
    positions = []
    for k in range(200):
        e.step(action)
        assert not e.tea.air and not e.tea.pools
        if k >= 25:
            positions.append(d.body("counter_cup").xpos.copy())
    drift = np.ptp(positions, axis=0)
    print("Counter mug excursion mm", drift * 1000)
    assert drift.max() < 0.0005


def views(e):
    from pathlib import Path

    import glfw

    from realtime import Playback, Renderer, snapshot, window

    path = Path("outputs/payload")
    path.mkdir(parents=True, exist_ok=True)
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1280, 960))
        out = ctx.simple_framebuffer(r.size)
        for amount in (1, 0.5, 0):
            p = Playback(e, "busy", 18, amount)
            p.reset(cloth=True)
            for _ in range(12):
                p.step()
            c = p.camera
            c.target = e.d.body("cup").xpos.copy()
            c.eye = c.target + [-0.184, -0.254, 0.265]
            c.mm = 57
            r.draw(c, out)
            snapshot(out, path / f"serving-{int(amount * 100)}.png")
            assert ctx.error == "GL_NO_ERROR"
        p = Playback(e)
        c = p.camera
        c.target = e.d.body("counter_cup").xpos + [-0.11, 0, -0.006]
        c.eye = c.target + [-0.224, -0.62, 0.38]
        c.mm = 46
        r.draw(c, out)
        snapshot(out, path / "kitchen.png")
    finally:
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--views", action="store_true")
    args = parser.parse_args()
    with Apartment() as env:
        check(env)
        if args.views:
            views(env)
