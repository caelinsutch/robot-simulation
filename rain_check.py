"""Exercise the pane solver independently, then photograph fixed wet and dry poses."""

import sys
from pathlib import Path

import glfw
import numpy as np
from PIL import Image

from grip_demo import encoder
from rain import Rain
from realtime import Apartment, Playback, Renderer, window
from textiles import library

OUT = Path("outputs/rain")


def physics():
    lib = library()
    # Stage a known airborne trajectory and a second drop hitting the frame.
    shower = Rain(7, 0, lib)
    from rain import Shower

    shower.air = Shower(7, 2 / 25500)
    shower.rate = 1
    air = shower.air
    air.xyz[:] = [[0.007, 0.45, 1.11], [0.007, 1.01, 1.2]]
    air.radius[:] = 0.0006
    initial = air.xyz.copy()
    expected = initial[0, 1:] - 0.007 * air.velocity[0, 1:] / air.velocity[0, 0]
    shower.step()
    assert shower.count == air.impacts == 1
    np.testing.assert_allclose(shower.drops[0, :2], expected * 1000, atol=0.0002)
    np.testing.assert_allclose(shower.received, 4 * np.pi * 0.6**3 / 3, rtol=1e-6)
    r = Rain(18, 0, lib)
    r.spawn(4)
    d = r.drops[:4]
    # Two overlapping beads exceed the pinning threshold together.
    d[:, :3] = [[413, 1250, 1.8], [414, 1250, 1.8], [807, 920, 0.9], [120, 847, 3]]
    d[:, 4] = 2.0943951 * d[:, 2] ** 3
    d[:, 5] = 0
    d[-1, 3] = 320
    total = d[:, 4].sum(dtype=float)
    r.step()
    assert r.count == 2 and r.drained[0] > 55
    assert abs(r.drained[0] + d[:2, 4].sum() - total) < 1e-5
    assert d[0, 3] > 0 and d[1, 3] == 0
    for _ in range(15):
        r.step()
    assert r.count > 2 and d[0, 1] < 1210
    a, b = Rain(18, 1, lib), Rain(18, 1, lib)
    for _ in range(55):
        a.step()
        b.step()
    np.testing.assert_array_equal(a.drops, b.drops)
    assert (
        a.count < a.capacity
        and abs(
            a.received - a.drained[0] - a.lost - a.drops[: a.count, 4].sum(dtype=float)
        )
        < 0.02
    )
    print(
        "Coalescence, pinning, trailing beads, drainage, replay and water balance passed.",
        flush=True,
    )


def render(e, movie):
    p = Playback(e, "busy", 18, household=True, clouds=1)
    c = p.camera
    _, ctx = window(False)
    ff = None
    try:
        r = Renderer(ctx, e, (1280, 800))
        out = ctx.simple_framebuffer(r.size)

        def draw(name=None):
            r.draw(c, out)
            assert ctx.error == "GL_NO_ERROR"
            rgb = out.read()
            if not name:
                return rgb
            img = np.frombuffer(rgb, "u1").reshape(800, 1280, 3)[::-1]
            Image.fromarray(img).save(OUT / f"{name}.png")
            return img.astype(float)

        def toggle():
            p.on_key(None, glfw.KEY_W, 0, glfw.PRESS, glfw.MOD_SHIFT)

        p.on_key(None, glfw.KEY_W, 0, glfw.PRESS, 0)

        def depth():
            return np.frombuffer(r.norm.read(), "f2").reshape(-1, 4)[:, 3]

        dry = draw("dry")
        opaque = depth() > 0
        toggle()
        wet = draw("wide")
        np.testing.assert_array_equal(depth() > 0, opaque)
        assert (depth() < 0).sum() > 10000
        print("wide", np.abs(wet - dry).mean(), flush=True)
        assert np.count_nonzero(np.abs(wet - dry).max(2) > 12) > 100
        toggle()
        np.testing.assert_allclose(draw("restored"), dry, atol=1)
        toggle()
        c.eye = np.array([-2.74, -1.12, 1.94])
        c.target = np.array([-3.32, -1.16, 1.98])
        c.mm = 48
        a = draw("detail")
        tick = e.rain.tick
        np.testing.assert_allclose(draw("held"), a, atol=1)
        c.daylight = False
        storm = draw("dusk")
        r.rain_map.visible = False
        beads = draw("beads-only")
        r.rain_map.visible = True
        changed = (np.abs(storm - beads).max(2) > 3).sum()
        print("Dusk pixels affected by airborne drops", changed, flush=True)
        assert changed > 1000
        assert tick == e.rain.tick
        c.daylight = True
        if movie:
            ff = encoder(out, "Rain")
            for frame in range(150):
                c.daylight = frame < 75
                ff.stdin.write(draw())
                e.rain.step()
                e.rain.step()
        else:
            for _ in range(200):
                e.rain.step()
        c.daylight = True
        b = draw("later")
        assert np.count_nonzero(abs(a - b).max(2) > 18) > 600
        tick = e.rain.tick
        e.step(e.normalize(e.d.ctrl))
        assert e.rain.tick == tick + 1
        print("Matched panes and time checks passed", flush=True)
    finally:
        if ff:
            ff.stdin.close()
            assert ff.wait() == 0
        ctx.release()
        glfw.terminate()


def projections(v):
    from backsplash import FACE
    from glaze_check import window_pixels
    from realtime import Camera, lens, tile_camera

    r = v.gpu
    c = Camera()
    c.eye = np.array([1.64, 2.17, 1.18])
    c.target = np.array([0.82, FACE, 1.211])
    c.mm = 34
    vp, _ = lens(c.eye, c.target, 10.125 / c.mm, 1.6)
    source, _ = tile_camera(c.eye, vp)
    dest = v.ctx.simple_framebuffer(r.size)

    def tile(on):
        r.rain_map.visible = on
        r.draw(c, dest)
        w, h = r.tile_view.size
        return np.frombuffer(r.tile_view.read(), "f2").reshape(h, w, 4).astype(float)

    a, b = tile(False), tile(True)
    mask = window_pixels(b, source)
    change = np.max(np.abs(a - b), axis=2)
    print("Reflected texels", (change[mask] > 0.0001).sum(), flush=True)
    assert (change[mask] > 0.0001).sum() > 5
    assert not change[~mask].any() or np.max(change[~mask]) < 0.2
    # Project a single falling drop through two pupil positions. Check
    # the centroid against an independent pinhole projection in mm.
    rain = v.unwrapped.rain
    air = rain.air
    air.particles = np.array([[1.5, 0.8, 1.06, -1.0, -0.8, -6.0, 0.0015]], "f")
    rain.tick += 1
    m = r.rain_map
    m.update(rain)
    dest.use()
    for y in (-0.94, -0.86):
        eye = np.array([-1.1, y, 1.54])
        m.project(eye, 3)
        w, h = m.air.size
        field = np.frombuffer(m.air.read(), "f2").reshape(h, w).astype(float)
        rows, cols = np.nonzero(field)
        at = (
            np.average(np.c_[cols + 0.5, rows + 0.5], axis=0, weights=field[rows, cols])
            / 800
        )
        particle = np.array([-4.82, -1.0, 1.95]) - 0.003 * np.array([1.0, -0.8, -6.0])
        mid = eye + (particle - eye) * ((-3.32 - eye[0]) / (particle[0] - eye[0]))
        np.testing.assert_allclose(at, mid[1:] - [-1.8, 0.89], atol=0.0003)
    assert v.ctx.error == "GL_NO_ERROR"


def camera():
    import mujoco as mj

    from vision import VisionApartment

    with VisionApartment(sensors=("head", "head_right")) as v:
        opts = {"layout": 18, "clouds": 1, "mess": "busy", "rain": 1}
        _, info = v.reset(seed=3, options=opts)
        e = v.unwrapped
        assert info["rain"] == 1
        e.d.qpos[:7] = [-1.23, -0.8, 0, 0, 0, 0, 1]
        e.d.joint("head_yaw_joint").qpos[0] = 0
        e.d.joint("head_pitch_joint").qpos[0] = -0.13
        mj.mj_forward(e.m, e.d)
        tick = e.rain.tick
        a = v.observation(None)
        assert v.observation_space.contains(a) and e.rain.tick == tick
        v.gpu.rain_map.visible = False
        beads = v.observation(None)
        v.gpu.rain_map.visible = True
        e.set_rain(0)
        b = v.observation(None)
        e.set_rain(1)
        c = v.observation(None)
        for key in v.sensors:
            delta = np.abs(a[key].astype(float) - b[key])
            print(key, (delta.max(2) > 3).sum(), flush=True)
            Image.fromarray(a[key]).save(OUT / f"{key}.png")
            assert (delta.max(2) > 3).sum() > 50
            changed = (abs(a[key].astype(float) - beads[key]).max(2) > 2).sum()
            print("Streak pixels", key, changed, flush=True)
            assert changed > 10
            np.testing.assert_allclose(a[key], c[key], atol=1)
        assert v.ctx.error == "GL_NO_ERROR"
        projections(v)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if "--long" in sys.argv:
        water = Rain(18, 1, library())
        for _ in range(6000):
            water.step()
            assert water.count < water.capacity
        live = water.drops[: water.count]
        error = (
            water.received - water.drained[0] - water.lost - live[:, 4].sum(dtype=float)
        )
        print(
            "Drops, moving drops, balance error (uL)",
            water.count,
            (live[:, 3] > 1).sum(),
            error,
        )
        assert abs(error) < 0.02 and np.isfinite(live).all() and (live[:, 3] > 1).any()
        sys.exit()
    if "--camera" in sys.argv:
        camera()
        sys.exit()
    physics()
    with Apartment(look_at_table=True) as e:
        render(e, "--movie" in sys.argv)
