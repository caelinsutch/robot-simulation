"""Probe grounded and lifted Taku poses with identical camera and lighting."""

import sys
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np
from PIL import Image

from floor_visibility import PATH, SIZE
from realtime import Apartment, Camera, Renderer, snapshot, window


def verify_bake():
    atlas = np.asarray(Image.open(PATH)) / 255.0
    assert atlas.shape == (SIZE, SIZE, 4)

    def sample(x, y):
        return atlas[int((0.5 + y / 1.8) * SIZE), int((0.5 + x / 1.8) * SIZE), :3]

    for x in (-0.29, 0.26):
        for y in (-0.204, 0.204):
            contact, low, high = sample(x, y)
            assert contact > 0.96 and contact > low > high
    # The rear skirt projects farther than the recessed front.
    assert sample(-0.32, 0)[0] > sample(0.32, 0)[0] + 0.2
    for x in (-0.29, 0.29):
        for y in (-0.69, 0.69):
            t = int((0.5 + y / 3.2) * SIZE)
            k = int((0.5 + x / 2.4) * SIZE)
            assert atlas[t, k, 3] > 0.9
            assert atlas[t, k + 12, 3] < 0.5


def render(e, label):
    e.reset(
        seed=3, options={"household": True, "layout": 18, "mess": "busy", "clouds": 1}
    )
    folder = Path("outputs/ground")
    folder.mkdir(exist_ok=True, parents=True)
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1200, 800))
        out = ctx.simple_framebuffer(r.size)
        c = Camera()
        for name, yaw, height, eye, aim, mm in [
            ("base", 0, 0, [0.503, -1.15, 0.201], [0, 0, 0.089], 42),
            ("turned", 1.03, 0, [0.503, -1.15, 0.201], [0, 0, 0.089], 42),
            ("lifted", 1.03, 0.16, [0.503, -1.15, 0.201], [0, 0, 0.089], 42),
            ("table", 0, 0, [1.85, -1.38, 0.319], [0.94, -0.38, 0.17], 43),
            ("room", 0, 0, [2.7, -2.28, 1.55], [0.38, 0.38, 0.62], 30),
        ]:
            e.d.qpos[:7] = [0, 0, height, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            mj.mj_forward(e.m, e.d)
            c.eye = np.array(eye)
            c.target = np.array(aim)
            c.mm = mm
            r.draw(c, out)
            assert ctx.error == "GL_NO_ERROR"
            snapshot(out, folder / f"{label}-{name}.png")
            pixels = np.frombuffer(out.read(), np.uint8).astype(int)
            # Disable just the traced floor term, retaining all lighting,
            # parallax, screen occlusion, reflections and the robot itself.
            saved = r.ground
            r.ground = ctx.texture((1, 1), 4, bytes(4))
            r.draw(c, out)
            ref = np.frombuffer(out.read(), np.uint8).astype(int)
            r.ground.release()
            r.ground = saved
            delta = ref - pixels
            print(name, delta.max(), np.count_nonzero(delta > 4), flush=True)
            assert ctx.error == "GL_NO_ERROR" and np.count_nonzero(delta > 4) > 100
            if name == "lifted":
                # Keep the raised geometry and table fixed, replacing only
                # the two higher samples with the ground contact field.
                atlas = np.array(Image.open(PATH))
                atlas[:, :, 1:3] = atlas[:, :, 0:1]
                r.ground = ctx.texture((SIZE, SIZE), 4, atlas.tobytes())
                r.ground.build_mipmaps()
                r.ground.repeat_x = r.ground.repeat_y = False
                r.draw(c, out)
                locked = np.frombuffer(out.read(), np.uint8).astype(int)
                r.ground.release()
                r.ground = saved
                change = (pixels - locked).reshape(800, 1200, 3)
                patch = change[180:380, 420:780]
                print("Lift gain in exposed floor patch", patch.mean(), flush=True)
                assert patch.mean() > 1 and ctx.error == "GL_NO_ERROR"
    finally:
        glfw.terminate()


if __name__ == "__main__":
    verify_bake()
    with Apartment(look_at_table=True) as env:
        render(env, sys.argv[1] if len(sys.argv) > 1 else "after")
