"""Measure projected glazing in the linear floor buffer as the view changes."""

import argparse
from pathlib import Path

import glfw
import numpy as np

from grip_demo import encoder
from realtime import (
    FLOOR_CORNERS,
    PANE_X,
    Apartment,
    Camera,
    Renderer,
    snapshot,
    window,
)


def inspect(r, eye):
    # Invert the mirrored projection at pixel centres, independently of
    # the renderer. A visible pane fragment stores its height above the floor.
    w, h = r.parquet.size
    im = np.frombuffer(r.parquet.read(), np.float16).reshape(h, w, 4).astype(float)
    lo, hi = FLOOR_CORNERS[:, :2].min(0), FLOOR_CORNERS[:, :2].max(0)
    x, y = [
        a + (np.arange(n) + 0.5) / n * (b - a)
        for a, b, n in zip(lo, hi, (w, h), strict=True)
    ]
    scale = (PANE_X - eye[0]) / np.minimum(x - eye[0], -0.00001)
    z = eye[2] * (scale - 1)
    across = eye[1] + (y[:, None] - eye[1]) * scale
    aperture = (abs(across + 0.8) < 0.94) & (abs(z - 1.69) < 0.74)
    visible = aperture & (abs(im[:, :, 3] - z) < 0.002)
    assert np.isfinite(im).all() and aperture.sum() > 500
    ratio = visible.sum() / aperture.sum()
    light = im[visible, :3].mean(1)
    print(
        "pane pixels",
        visible.sum(),
        "fraction",
        round(ratio, 3),
        "radiance",
        np.percentile(light, [10, 50, 90]) if light.size else "-",
        flush=True,
    )
    return ratio, light


def run(e, movie):
    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    action = e.normalize(e.d.ctrl)
    for _ in range(20):
        e.step(action)
    _, ctx = window(False)
    root = Path("outputs/parquet")
    root.mkdir(parents=True, exist_ok=True)
    ff = None
    try:
        r = Renderer(ctx, e, (1440, 960))
        out = ctx.simple_framebuffer(r.size)
        c = Camera()
        c.mm = 24
        c.target = np.array([-1.55, -0.64, 0.51])
        for label, closure in [
            ("open", 0.0),
            ("half", 0.5),
            ("closed", 1.0),
            ("twilight", 0.0),
        ]:
            e.curtains = closure
            c.eye = np.array([2.47, -1.84, 0.64])
            c.daylight = label != "twilight"
            r.draw(c, out)
            snapshot(out, root / f"pane-{label}.png")
            ratio, values = inspect(r, c.eye)
            if label == "open":
                start = ratio
                day = values
                assert start > 0.08 and np.ptp(np.percentile(day, [10, 90])) > 0.08
            elif label == "half":
                middle = ratio
            elif label == "closed":
                assert start > middle > ratio and ratio < 0.05
            else:
                assert np.isclose(start, ratio) and day.mean() > values.mean() * 2
            assert ctx.error == "GL_NO_ERROR"
        if movie:
            c.daylight = True
            ff = encoder(out, "Window-on-parquet")
            for i in range(90):
                u = 0.5 - 0.5 * np.cos(np.pi * i / 89.0)
                c.eye = np.array([2.47, -1.84 + 0.74 * u, 0.64 - 0.25 * u])
                r.draw(c, out, reuse_shadows=i != 0)
                if i in (0, 45, 89):
                    ratio, values = inspect(r, c.eye)
                    assert ratio > 0.05 and np.std(values) > 0.02
                ff.stdin.write(out.read())
                assert ctx.error == "GL_NO_ERROR"
    finally:
        ctx.release()
        glfw.terminate()
        if ff:
            ff.stdin.close()
            assert ff.wait() == 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--movie", action="store_true")
    with Apartment(look_at_table=True) as e:
        run(e, p.parse_args().movie)
