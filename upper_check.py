"""Matched daylight views of the moving walnut doors."""

import sys
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from realtime import Camera, Renderer, snapshot, window
from run import Apartment


def panels(m):
    from cabinet_finish import front

    v, f = front(upper=True)
    assert np.all(np.ptp(v[f, 7], axis=1) < 1)
    for i in range(4):
        g = m.geom(f"door{i}_field")
        np.testing.assert_allclose(
            g.pos, [(1 if i % 2 == 0 else -1) * 0.277, 0.0035, 0], atol=1e-8
        )
        # Compare the two flat front surfaces against the collision boxes.
        face = v[(v[:, 7] < 1) & (v[:, 4] < -0.999)]
        lip = face[:, 1].min()
        field = face[np.abs(face[:, 6]) < 0.20, 1].min()
        np.testing.assert_allclose(
            [field, field - lip], [g.pos[1] - g.size[1], 0.007], atol=1e-7
        )
        np.testing.assert_allclose(v[:, 1].max(), g.pos[1] + g.size[1], atol=1e-7)


def views(e, label):
    panels(e.m)
    folder = Path("outputs/uppers")
    folder.mkdir(exist_ok=True, parents=True)
    e.reset(seed=3, options={"mess": "busy", "layout": 18, "household": True})
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1440, 960))
        out = ctx.simple_framebuffer(r.size)
        c = Camera()
        for tag, eye, target, mm in [
            ("wide", (0.44, -0.35, 1.52), (-0.62, 2.53, 1.7), 35),
            ("close", (-0.73, 1.94, 1.68), (-1.19, 2.54, 1.84), 54),
            ("open", (0.45, 1.0, 1.73), (-0.4, 2.54, 2.0), 36),
        ]:
            if tag == "open":
                e.d.joint("door2").qpos[0] = 1.29
                mj.mj_forward(e.m, e.d)
            c.eye = np.array(eye)
            c.target = np.array(target)
            c.mm = mm
            r.draw(c, out)
            snapshot(out, folder / f"{label}-{tag}.png")
        e.d.joint("door2").qpos[0] = 0
        e.d.qpos[:7] = [-0.63, 1.27, 0, 0.70710678, 0, 0, 0.70710678]
        e.d.joint("head_yaw_joint").qpos[0] = 0
        e.d.joint("head_pitch_joint").qpos[0] = -0.55
        mj.mj_forward(e.m, e.d)
        c.sensor = "head"
        head = ctx.simple_framebuffer((640, 480))
        r.draw(c, head)
        snapshot(head, folder / f"{label}-head.png")
        assert ctx.error == "GL_NO_ERROR"
    finally:
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    with Apartment(look_at_table=True) as env:
        views(env, sys.argv[1] if len(sys.argv) > 1 else "after")
