"""Inspect plate contact at a fixed camera, including lift and tilt."""

import sys
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np
from PIL import Image

from realtime import Apartment, Camera, Renderer, snapshot, window
from tableware import dish


def check(label):
    folder = Path("outputs/ware")
    folder.mkdir(parents=True, exist_ok=True)
    with Apartment(look_at_table=True) as e:
        e.reset(seed=3, options={"mess": "busy", "layout": 18})
        table = e.m.geom("worktop")
        z = e.d.geom("worktop").xpos[2] + table.size[2]
        vertices = dish(4)[0][:, :3]
        samples = []
        _, ctx = window(False)
        try:
            r = Renderer(ctx, e, (1280, 800))
            out = ctx.simple_framebuffer(r.size)

            def draw(name, target, offset):
                cam = Camera()
                cam.target = np.array(target)
                cam.eye = cam.target + offset
                cam.mm = 44
                r.draw(cam, out)
                assert ctx.error == "GL_NO_ERROR"
                snapshot(out, folder / f"{label}-{name}.png")

            draw("stack", e.d.body("plate1").xpos, [-0.303, -0.30, 0.105])
            for name, lift, a in [
                ("rest", 0, 0),
                ("lift", 0.025, 0),
                ("high", 0.105, 0),
                ("tilt", 0, 0.33),
            ]:
                e.d.joint("free_plate4").qpos[:] = [
                    0.845,
                    -0.32,
                    z - (vertices @ [0, np.sin(a), np.cos(a)]).min() + lift,
                    np.cos(a / 2),
                    np.sin(a / 2),
                    0,
                    0,
                ]
                mj.mj_forward(e.m, e.d)
                draw(name, [0.857, -0.32, z + 0.019], [0.40, 0.060, 0.119])
                if not a:
                    # Fixed patch of wood just below the resting plate's silhouette.
                    with Image.open(folder / f"{label}-{name}.png") as image:
                        samples.append(np.asarray(image)[575:605, 620:660, :3].mean())
            print("Wood brightness at 0, 25 and 105 mm lift", np.round(samples, 1))
            assert np.all(np.diff(samples) > 2), samples
        finally:
            ctx.release()
            glfw.terminate()


if __name__ == "__main__":
    check(sys.argv[1] if len(sys.argv) > 1 else "contact")
