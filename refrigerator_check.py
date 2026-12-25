"""Compare door finish in the live renderer and Taku head camera."""

import sys
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from realtime import Apartment, Camera, Renderer, snapshot, window


def check(label):
    folder = Path("outputs/refrigerator")
    folder.mkdir(exist_ok=True, parents=True)
    with Apartment(look_at_table=True) as e:
        e.reset(seed=3, options={"mess": "busy", "layout": 18})
        _, ctx = window(False)
        try:
            r = Renderer(ctx, e, (1440, 960))
            out = ctx.simple_framebuffer(r.size)
            c = Camera()
            for name, eye, target, mm in [
                ("room", [-1.34, 0.48, 1.47], [-2.21, 2.12, 1.24], 32),
                ("grip", [-1.99, 1.57, 1.28], [-2.178, 2.12, 1.25], 65),
            ]:
                c.eye = np.array(eye)
                c.target = np.array(target)
                c.mm = mm
                r.draw(c, out)
                snapshot(out, folder / f"{label}-{name}.png")
            # Keep all props and lighting fixed for the finish comparison.
            original = e.marks.copy()
            frames = []
            for kind in ("busy", "tidy", "replay"):
                e.marks[:] = 0 if kind == "tidy" else original
                r.draw(c, out)
                frames.append(np.frombuffer(out.read(), np.uint8))
                if kind == "tidy":
                    snapshot(out, folder / f"{label}-clean.png")
            delta = np.abs(frames[0].astype(int) - frames[1])
            print("Changed RGB values", np.count_nonzero(delta > 4))
            assert (delta > 4).sum() > 500
            np.testing.assert_array_equal(frames[0], frames[2])
            e.d.qpos[:7] = [-2.14, 1.24, 0, 0.70710678, 0, 0, 0.70710678]
            e.d.joint("head_yaw_joint").qpos[0] = 0
            e.d.joint("head_pitch_joint").qpos[0] = 0.06
            mj.mj_forward(e.m, e.d)
            c.sensor = "head"
            head = ctx.simple_framebuffer((640, 360))
            r.draw(c, head)
            snapshot(head, folder / f"{label}-head.png")
            assert ctx.error == "GL_NO_ERROR"
        finally:
            ctx.release()
            glfw.terminate()


if __name__ == "__main__":
    check(sys.argv[1] if len(sys.argv) > 1 else "after")
