"""Check the foliage and scanned pots in grazing light and against the window."""

import argparse
from pathlib import Path

import glfw
import numpy as np

from realtime import Apartment, Camera, Renderer, snapshot, window


def silhouettes(r):
    """The production shadow pass must remove the atlas background only."""
    import moderngl as gl

    from foliage import LEAVES
    from realtime import lens, matrix

    ctx = r.ctx
    depth = ctx.depth_texture((768, 512))
    fb = ctx.framebuffer(depth_attachment=depth)
    fb.use()
    ctx.enable(gl.DEPTH_TEST)
    r.compression.use(8)
    r.white.use(10)
    r.depth["pad"] = -1
    for mode in LEAVES:
        casters = []
        for i, _, caster, _, _, kind in r.draws:
            if mode != kind:
                continue
            geom = r.env.d.geom(i)
            pose = np.eye(4)
            pose[:3, :3] = geom.xmat.reshape(3, 3)
            pose[:3, 3] = geom.xpos
            casters.append((matrix(pose), caster))
        assert casters
        eye, aim = (
            ((-1.72, -2.69, 1.19), (-2.45, -2.12, 1.37))
            if mode == -14
            else ((-0.68, 1.82, 1.44), (-1.06, 2.48, 1.23))
        )
        vp, _ = lens(np.array(eye), np.array(aim), 0.38, 1.5)
        r.depth["vp"].write(matrix(vp))

        def draw(masked, casters=casters):
            fb.clear()
            for transform, mesh in casters:
                r.depth["model"].write(transform)
                (mesh if masked else mesh.mesh).render()
            return np.frombuffer(depth.read(), np.float32) < 1

        cut = draw(True)
        opaque = draw(False)
        assert not np.any(cut & ~opaque)
        ratio = cut.sum() / opaque.sum()
        print("Leaf shadow area retained", mode, round(ratio, 3), flush=True)
        assert 0.55 < ratio < 0.995
    ctx.disable(gl.DEPTH_TEST)
    fb.release()
    depth.release()


def views(e, label):
    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    a = e.normalize(e.d.ctrl)
    for _ in range(16):
        e.step(a)
    plant = e.d.body("succulent").xpos.copy()
    _, ctx = window(False)
    folder = Path("outputs/plants")
    folder.mkdir(parents=True, exist_ok=True)
    try:
        r = Renderer(ctx, e, (1440, 960))
        silhouettes(r)
        out = ctx.simple_framebuffer(r.size)
        for name, eye, aim, mm in [
            ("room", (-0.21, -0.71, 1.22), (-2.47, -2.18, 0.96), 25),
            ("pot", (-1.73, -1.78, 0.78), (-2.41, -2.24, 0.544), 39),
            ("leaves", (-2.04, -1.82, 1.52), (-2.46, -2.15, 1.36), 45),
            ("window", (-1.72, -2.69, 1.19), (-2.45, -2.12, 1.37), 36),
            ("kitchen", (-0.68, 1.82, 1.44), (-1.06, 2.48, 1.23), 35),
            ("table", plant + [-0.18, -0.207, 0.191], plant + [0, 0, 0.043], 36),
            ("dusk", (-1.72, -2.69, 1.19), (-2.45, -2.12, 1.37), 36),
            ("closed", (-1.72, -2.69, 1.19), (-2.45, -2.12, 1.37), 36),
        ]:
            c = Camera()
            c.eye, c.target, c.mm = np.array(eye), np.array(aim), mm
            c.daylight = name != "dusk"
            e.curtains = float(name == "closed")
            r.draw(c, out)
            snapshot(out, folder / f"{label}-{name}.png")
            assert ctx.error == "GL_NO_ERROR"
    finally:
        ctx.release()
        glfw.terminate()


def head():
    import mujoco as mj
    from PIL import Image

    from vision import VisionApartment

    with VisionApartment(sensors=("head",)) as v:
        v.reset(seed=3, options={"mess": "busy", "layout": 18})
        e = v.unwrapped
        e.d.qpos[:7] = [-1.36, -2.38, 0.0, 0.0, 0.0, 0.0, 1.0]
        e.d.joint("head_yaw_joint").qpos[0] = -0.24
        e.d.joint("head_pitch_joint").qpos[0] = 0.085
        mj.mj_forward(e.m, e.d)
        images = []
        for lighting in (True, False, True):
            v.cam.daylight = lighting
            obs = v.observation(None)
            assert v.observation_space.contains(obs) and v.ctx.error == "GL_NO_ERROR"
            images.append(obs["head"])
        np.testing.assert_array_equal(images[0], images[2])
        assert not np.array_equal(images[0], images[1])
        for name, img in zip(("day", "dusk"), images[:2], strict=True):
            Image.fromarray(img).save(f"outputs/plants/head-{name}.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("label", nargs="?", default="after")
    p.add_argument("--head", action="store_true")
    args = p.parse_args()
    with Apartment(look_at_table=True) as e:
        views(e, args.label)
    if args.head:
        head()
