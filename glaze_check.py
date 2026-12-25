"""Locate a reflected mug and a window independently of the tile shader."""

import argparse
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from backsplash import FACE, FOOT, HEAD, LEFT, RIGHT
from realtime import (
    PANE_X,
    TILE_CORNERS,
    Apartment,
    Camera,
    Renderer,
    lens,
    snapshot,
    tile_camera,
    window,
)


def window_pixels(image, source):
    # Extend a ray through each reflected texel to the western pane.
    rows, cols = image.shape[:2]
    x = LEFT + (np.arange(cols) + 0.5) * (RIGHT - LEFT) / cols
    z = FOOT + (np.arange(rows) + 0.5) * (HEAD - FOOT) / rows
    t = (PANE_X - source[0]) / np.minimum(x - source[0], -1e-6)
    y = source[1] + (FACE - source[1]) * t
    height = source[2] + (z[:, None] - source[2]) * t
    aperture = (abs(y + 0.8) < 0.96) & (abs(height - 1.69) < 0.76)
    visible = aperture & (abs(image[:, :, 3] - (FACE - y)) < 0.003)
    assert aperture.sum() > 500
    print("Window hits", visible.sum(), "of", aperture.sum(), flush=True)
    return visible


def inspect(e, ctx, movie):
    folder = Path("outputs/glaze")
    folder.mkdir(exist_ok=True, parents=True)
    e.reset(seed=3, options={"mess": "busy", "layout": 18, "serving": 0})
    action = e.normalize(e.d.ctrl)
    for _ in range(12):
        e.step(action)
    r = Renderer(ctx, e, (1440, 900))
    out = ctx.simple_framebuffer(r.size)
    c = Camera()
    c.eye = np.array([1.64, 2.17, 1.18])
    c.target = np.array([0.82, FACE, 1.211])
    c.mm = 34
    vp, _ = lens(c.eye, c.target, 10.125 / c.mm, 1.6)
    source, m = tile_camera(c.eye, vp)
    np.testing.assert_allclose(source, [c.eye[0], 2 * FACE - c.eye[1], c.eye[2]])
    corners = TILE_CORNERS @ m.T
    np.testing.assert_allclose(
        corners[:, :2] / corners[:, 3:], [[-1, -1], [-1, 1], [1, -1], [1, 1]], atol=1e-6
    )
    assert tile_camera(source, vp) is None

    def frame(label):
        r.draw(c, out)
        snapshot(out, folder / f"{label}.png")
        assert ctx.error == "GL_NO_ERROR"
        w, h = r.tile_view.size
        image = (
            np.frombuffer(r.tile_view.read(), np.float16).reshape(h, w, 4).astype(float)
        )
        assert np.isfinite(image).all()
        return image

    cup = e.d.joint("free_counter_cup")
    cup.qpos[:] = [0.99, 2.778, 0.94 + 1.04 * 0.044, 1, 0, 0, 0]
    mj.mj_forward(e.m, e.d)
    e.curtains = 0.0
    opened = frame("open")
    exposed = window_pixels(opened, source)
    e.curtains = 1.0
    closed = frame("closed")
    covered = window_pixels(closed, source)
    pos = source + (cup.qpos[:3] - source) * (FACE - source[1]) / (
        cup.qpos[1] - source[1]
    )
    w, h = r.tile_view.size
    x = int((pos[0] - LEFT) * w / (RIGHT - LEFT))
    z = int((pos[2] - FOOT) * h / (HEAD - FOOT))
    # The ray to the centre hits the near wall of the mug, not its axis.
    ray = source[:2] - cup.qpos[:2]
    expected = FACE - cup.qpos[1] - 0.044 * 0.98 * ray[1] / np.linalg.norm(ray)
    cup.qpos[0] -= 0.36
    mj.mj_forward(e.m, e.d)
    moved = frame("moved")
    print("Reflected depth before and after", closed[z, x], moved[z, x], flush=True)
    assert abs(closed[z, x, 3] - expected) < 0.003
    assert moved[z, x, 3] > closed[z, x, 3] + 0.05
    assert exposed.sum() > 500 and covered.sum() < 0.25 * exposed.sum()
    e.curtains = 0.0
    if movie:
        from grip_demo import encoder

        movie_out = encoder(out, "Window-on-glaze")
        try:
            for k in range(100):
                t = (1 - np.cos(np.pi * k / 99)) * 0.5
                c.eye = np.array([1.88 - 0.82 * t, 2.18 - 0.17 * t, 1.22 + 0.07 * t])
                c.target = np.array([0.82 - 0.62 * t, 2.84, 1.15])
                c.mm = 33
                r.draw(c, out, reuse_shadows=k > 0)
                assert ctx.error == "GL_NO_ERROR"
                if k in (0, 49, 99):
                    snapshot(out, folder / f"orbit-{k}.png")
                movie_out.stdin.write(out.read())
        finally:
            movie_out.stdin.close()
            assert movie_out.wait() == 0
    e.d.qpos[:7] = [1.29, 1.55, 0, 0.70710678, 0, 0, 0.70710678]
    e.d.joint("head_yaw_joint").qpos[0] = 0.32
    e.d.joint("head_pitch_joint").qpos[0] = 0.16
    mj.mj_forward(e.m, e.d)
    c.sensor = "head"
    head = ctx.simple_framebuffer((640, 360))
    r.draw(c, head)
    snapshot(head, folder / "head.png")
    assert ctx.error == "GL_NO_ERROR"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--movie", action="store_true")
    args = parser.parse_args()
    with Apartment(look_at_table=True) as e:
        _, ctx = window(False)
        try:
            inspect(e, ctx, args.movie)
        finally:
            ctx.release()
            glfw.terminate()
