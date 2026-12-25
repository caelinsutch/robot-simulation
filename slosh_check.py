"""Move a level plate through a prescribed short stroke and measure the wave."""

import sys
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from dishwater import AREA, BED, INSIDE, X, Y
from grip_demo import encoder
from realtime import Apartment, Camera, Renderer, snapshot, window

OUT = Path("outputs/dishes")


def trial(e, direction, draw=None):
    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    w = e.tea.tap.dishes
    b = e.m.body("plate4").id
    j = e.d.joint("free_plate4")
    j.qpos[:] = [0.845, -0.32, 0.7469, 1, 0, 0, 0]
    w.ids = {b: 4}
    w.active.add(4)
    h = w.pool[4]
    h[:] = np.maximum(0.0, 0.012 - BED) * INSIDE
    initial = w.volume
    e.tea.tap.emitted = initial
    rows = []
    for i in range(201):
        speed = min(0.12, max(0, (i - 10) * 0.012), max(0, (30 - i) * 0.012))
        j.qvel[:2] = direction * speed
        j.qpos[:2] += j.qvel[:2] * 0.02
        mj.mj_forward(e.m, e.d)
        for contact in e.d.contact:
            if b in e.m.geom_bodyid[contact.geom]:
                assert e.m.geom("worktop").id in contact.geom
        w.advance(e.d)
        assert h.min() >= 0 and np.isfinite(h).all()
        assert abs(w.volume - initial) < 1e-14 and not w.outflow.any()
        center = np.array([(h * X).sum(), (h * Y).sum()]) * AREA / initial
        rows.append([i * 0.02, speed, *center, h.max()])
        if i < 10:
            assert np.ptp((h + BED)[h > 0.00001]) < 1e-10
        if draw and (i <= 90 or i % 2 == 0):
            draw(i)
    data = np.array(rows)
    along = data[:, 2:4] @ direction
    assert along[24] < -0.008 and along[50] > 0.005 and along[90] < -0.001
    assert abs(along[-10:]).max() < 0.0005
    print(
        "volume mL, lateral excursion mm, final amplitude mm",
        initial * 1e6,
        along.min() * 1000,
        along.max() * 1000,
        abs(along[-10:]).max() * 1000,
        flush=True,
    )
    return data


def movie(e):
    _, ctx = window(False)
    ff = None
    try:
        renderer = Renderer(ctx, e, (1440, 900))
        out = ctx.simple_framebuffer(renderer.size)
        cam = Camera()
        cam.target = np.array([0.857, -0.32, 0.759])
        cam.eye = cam.target + [0.40, 0.060, 0.119]
        cam.mm = 44
        ff = encoder(out, "Dish-slosh")

        def draw(i):
            if i > 90:
                return
            renderer.draw(cam, out)
            assert ctx.error == "GL_NO_ERROR"
            if i in (0, 24, 30, 40, 54, 90):
                snapshot(out, OUT / f"wave-{i}.png")
            data = out.read()
            ff.stdin.write(data)
            if i == 54:
                # Keep every pose fixed and replace just the free surface.
                h = e.tea.tap.dishes.pool[4]
                saved = h.copy()
                h[:] = np.maximum(0.0, 0.012 - BED) * INSIDE
                renderer.draw(cam, out)
                snapshot(out, OUT / "wave-flat.png")
                h[:] = saved
                diff = abs(
                    np.frombuffer(data, np.uint8).astype(int)
                    - np.frombuffer(out.read(), np.uint8)
                )
                changed = np.count_nonzero(diff.reshape(-1, 3).max(axis=1) > 6)
                print("wave pixels at fixed pose", changed, flush=True)
                assert changed > 500

        return trial(e, np.array([1.0, 0.0]), draw)
    finally:
        if ff:
            ff.stdin.close()
            assert ff.wait() == 0
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with Apartment(look_at_table=True) as e:
        a = movie(e) if "--movie" in sys.argv else trial(e, np.array([1.0, 0.0]))
        b = trial(e, np.array([0.0, 1.0]))
        np.testing.assert_allclose(a[:, 2], b[:, 3], atol=1e-10)
        np.testing.assert_allclose(a[:, 3], 0, atol=1e-10)
        np.savetxt(
            OUT / "slosh.csv",
            a,
            delimiter=",",
            header="seconds,plate_speed_m_s,water_x_m,water_y_m,max_depth_m",
        )
