"""Check free corner folds in household starts with stationary supports."""

from pathlib import Path

import glfw
import numpy as np

from realtime import Apartment, Camera, Renderer, snapshot, window

OUT = Path("outputs/corners")


def inspect_fold(t):
    p = t.p.reshape(t.n, t.n, 3)
    dy, dx = np.gradient(p, axis=(0, 1))
    down = np.cross(dx, dy)[:, :, 2] < 0
    assert np.isfinite(p).all()
    assert p[:, :, 2].min() > 0.741
    return down


def check_layers(t):
    # Cast vertical rays from the inside of the turned-back tip to
    # nonadjacent front-facing triangles of the same rendered shell.
    count = (2 * t.n - 1) ** 2
    v = t.draw()[:count]
    tip = v[v[:, 5] < -0.3]
    if not len(tip):
        return np.inf
    a, b, c = v[t.sheet_faces].transpose(1, 0, 2)

    def cross(u, v):
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    area = cross(b - a, c - a)
    keep = area > 1e-7
    a, b, c = a[keep], b[keep], c[keep]
    dist = tip[:, None, :2] - a[:, :2]
    s = cross(dist, c - a) / area[keep]
    u = cross(b - a, dist) / area[keep]
    hit = (s >= 0) & (u >= 0) & (u + s <= 1)
    hit &= np.sum((tip[:, None, 6:] - a[:, 6:]) ** 2, axis=2) > 0.13**2
    i, j = np.nonzero(hit)
    surface = a[j, 2] + s[i, j] * (b[j, 2] - a[j, 2]) + u[i, j] * (c[j, 2] - a[j, 2])
    return float(np.min(tip[i, 2] - surface, initial=np.inf))


def sweep(e):
    e.reset(seed=3, options={"household": True, "mess": "busy", "layout": 18})
    f = e.fabrics
    t = f.items["napkin"]
    gaps = []
    for level in ("busy", "slight"):
        for layout in range(100):
            t.reset(e.m)
            f.layout(e.robot)
            t.press(level, layout)
            t.turn_corner(level, layout)
            t.p[:, :2] += [0.021, 0.013]
            t.prev[:] = t.p
            f.settle_napkin(e.d)
            inspect_fold(t)
            gap = check_layers(t)
            if gap < 0.0001:
                print(level, layout, "gap mm", gap * 1000, flush=True)
            if np.isfinite(gap):
                gaps.append(gap)
    print(
        "folds with overlapping plies",
        len(gaps),
        "minimum gap mm",
        min(gaps) * 1000,
        flush=True,
    )
    assert min(gaps) > 0


def views(e):
    OUT.mkdir(exist_ok=True, parents=True)
    _, ctx = window(False)
    try:
        renderer = Renderer(ctx, e, (1280, 900))
        out = ctx.simple_framebuffer(renderer.size)
        c = Camera()
        for level, layout, folded in [
            ("busy", 18, True),
            ("busy", 37, True),
            ("slight", 42, False),
            ("slight", 3, True),
            ("busy", 5, False),
            ("tidy", 18, False),
        ]:
            e.reset(
                seed=3, options={"household": True, "mess": level, "layout": layout}
            )
            t = e.fabrics.items["napkin"]
            down = inspect_fold(t)
            assert bool(down.any()) == folded
            assert check_layers(t) > 0
            p = t.p.copy()
            np.testing.assert_array_equal(t.p, t.prev)
            e.fabrics.settle_napkin(e.d)
            assert np.max(abs(t.p - p)) < 0.001
            print(level, layout, down.sum(), np.ptp(p[:, 2]), flush=True)
            c.target = np.array([0.721, -0.278, 0.75])
            c.eye = c.target + [-0.24, -0.362, 0.337]
            c.mm = 53
            renderer.draw(c, out)
            snapshot(out, OUT / f"{level}-{layout}.png")
            assert ctx.error == "GL_NO_ERROR"
    finally:
        ctx.release()
        glfw.terminate()


def sensors():
    from unittest.mock import patch

    from PIL import Image

    from arms import MODELS
    from textiles import Textile
    from vision import VisionApartment

    OUT.mkdir(exist_ok=True, parents=True)
    opts = {"household": True, "mess": "busy", "layout": 37}
    for name in MODELS:
        with VisionApartment(robot=name) as env:
            first, _ = env.reset(seed=3, options=opts)
            assert env.observation_space.contains(first)
            sensor = env.sensors[0]
            Image.fromarray(first[sensor]).save(OUT / f"{name}.png")
            with patch.object(Textile, "turn_corner", return_value=None):
                flat, _ = env.reset(seed=3, options=opts)
            replay, _ = env.reset(seed=3, options=opts)
            for key in first:
                np.testing.assert_array_equal(first[key], replay[key])
            delta = np.max(abs(first[sensor].astype(int) - flat[sensor]), axis=2)
            print(name, sensor, "changed pixels", int((delta > 4).sum()), flush=True)
            assert (delta > 4).sum() > 15
            assert env.ctx.error == "GL_NO_ERROR"


if __name__ == "__main__":
    import sys

    if "--cameras" in sys.argv:
        sensors()
    else:
        with Apartment(look_at_table=True) as env:
            sweep(env)
            views(env)
