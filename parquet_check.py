"""Matched grazing and overhead views of the parquet under window light."""

import argparse
from pathlib import Path

import glfw
import numpy as np

from realtime import (
    FLOOR_CORNERS,
    Apartment,
    Camera,
    Renderer,
    horizontal_camera,
    lens,
    snapshot,
    window,
)


def rolling(e, r, out, label, movie):
    import mujoco as mj

    from grip_demo import encoder

    cam = Camera()
    cam.eye = np.array([1.43, -1.37, 0.228])
    cam.target = np.array([0.04, -1.69, 0.085])
    cam.mm = 27
    vp, _ = lens(cam.eye, cam.target, 10.125 / cam.mm, 1.5)
    source, view = horizontal_camera(cam.eye, vp, FLOOR_CORNERS)
    clip = FLOOR_CORNERS @ view.T
    np.testing.assert_allclose(
        clip[:, :2] / clip[:, 3:], [[-1, -1], [-1, 1], [1, -1], [1, 1]], atol=1e-6
    )
    ball = e.d.joint("free_weight")
    ball.qpos[:] = [0.04, -2.23, 0.121, 1, 0, 0, 0]
    ball.qvel[:] = [0, 0.68, 0, -0.68 / 0.12, 0, 0]
    mj.mj_forward(e.m, e.d)
    ff = encoder(out, "Parquet") if movie else None
    start = ball.qpos[1]
    pair = {e.m.geom("apt_floor").id, e.m.geom("weight_surface").id}
    contact = False
    try:
        for i in range(46):
            mj.mj_step(e.m, e.d, nstep=round(0.04 / e.m.opt.timestep))
            contact |= any(set(c.geom) == pair for c in e.d.contact)
            if ff is None and i not in (0, 22, 45):
                continue
            r.draw(cam, out)
            if ff:
                ff.stdin.write(out.read())
            if i in (0, 22, 45):
                snapshot(out, Path(f"outputs/parquet/{label}-ball-{i}.png"))
                # The central ray to the ball should record the height of
                # its near hemisphere in the reflected camera buffer.
                pos = e.d.body("weight").xpos
                ray = pos - source
                pixel = view @ np.r_[pos, 1.0]
                size = np.array(r.parquet.size)
                x, y = ((pixel[:2] / pixel[3] + 1.0) * 0.5 * size).astype(int)
                img = np.frombuffer(r.parquet.read(), np.float16).reshape(
                    *size[::-1], 4
                )
                expected = pos[2] - 0.12 * ray[2] / np.linalg.norm(ray)
                print(i, pos, expected, img[y, x, 3], flush=True)
                assert abs(img[y, x, 3] - expected) < 0.012
            assert r.ctx.error == "GL_NO_ERROR"
        assert contact and ball.qpos[1] - start > 0.7
    finally:
        if ff:
            ff.stdin.close()
            assert ff.wait() == 0


def views(e, label, movie):
    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    a = e.normalize(e.d.ctrl)
    for _ in range(12):
        e.step(a)
    _, ctx = window(False)
    folder = Path("outputs/parquet")
    folder.mkdir(parents=True, exist_ok=True)
    try:
        r = Renderer(ctx, e, (1440, 960))
        out = ctx.simple_framebuffer(r.size)
        for name, eye, aim, mm in [
            ("room", (2.95, -2.3, 1.08), (-0.85, 0.15, 0.56), 27),
            ("window", (2.54, -1.22, 0.37), (-0.88, -0.71, 0.31), 29),
            ("kitchen", (-0.76, 0.68, 0.34), (0.75, 2.2, 0.08), 32),
            ("rug", (0.21, -2.12, 0.125), (-0.66, -1.75, 0.045), 35),
            ("door", (1.97, 0.62, 0.39), (2.91, -0.84, 0.24), 34),
            ("dusk", (2.54, -1.22, 0.37), (-0.88, -0.71, 0.31), 29),
        ]:
            c = Camera()
            c.eye, c.target, c.mm = np.array(eye), np.array(aim), mm
            c.daylight = name != "dusk"
            r.draw(c, out)
            snapshot(out, folder / f"{label}-{name}.png")
            assert ctx.error == "GL_NO_ERROR"
        rolling(e, r, out, label, movie)
    finally:
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", nargs="?", default="after")
    parser.add_argument("--movie", action="store_true")
    args = parser.parse_args()
    with Apartment(look_at_table=True) as e:
        views(e, args.label, args.movie)
