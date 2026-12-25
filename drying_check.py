"""Stationary spill fixture for surface ageing, reset and mass balance."""

import argparse
from pathlib import Path

import glfw
import numpy as np
from PIL import Image

from drying import FLUX, MAX_MARKS
from realtime import Apartment, Camera, Playback, Renderer, snapshot, window
from tea import Tea
from tea_check import balance


def check(e):
    e.reset(seed=3)
    a, b = Tea(e.d), Tea(e.d)
    for tea in (a, b):
        tea.deposit(np.array([0.911, -0.33, 0.74]), 22e-6)
        tea.pools[0][4] = 0.05
    a.dry(3600)
    for _ in range(60):
        b.dry(60)
    np.testing.assert_allclose(a.pools, b.pools, atol=1e-12)
    assert 0 < a.drying.vapor < np.pi * 0.05**2 * FLUX * 3600
    a.dry(86400)
    assert not a.pools and len(a.drying.marks) == 1
    np.testing.assert_allclose(a.drying.vapor, 22e-6)
    for j in range(70):
        a.deposit(np.array([j * 0.03, 0.0, 0.0]), 0.05e-6)
        a.dry(3600 * 240)
    assert len(a.drying.marks) == MAX_MARKS
    print("Split-step, bounded history and complete drying passed", flush=True)


def age(e, p, r=None):
    p.reset(cloth=True)
    tea = e.tea
    t = tea.linens["towel"]
    n = tea.linens["napkin"]
    if r:
        out = r.ctx.simple_framebuffer(r.size)
        cam = p.camera

        def views(label):
            for name, target, offset, lens in [
                ("counter", [1.035, 2.327, 0.94], [-0.144, -0.42, 0.391], 48),
                ("wood", [0.872, -0.421, 0.74], [-0.20, -0.392, 0.443], 47),
            ]:
                cam.target = np.array(target)
                cam.eye = cam.target + offset
                cam.mm = lens
                r.draw(cam, out)
                snapshot(out, f"outputs/drying/{name}-{label}.png")
                assert r.ctx.error == "GL_NO_ERROR"

        views("clean")
    # Several impacts on two surfaces, including direct hits on the linens.
    for x, y, z, ml in [
        (0.955, 2.293, 0.94, 23),
        (0.993, 2.319, 0.94, 8),
        (0.919, 2.343, 0.94, 0.74),
        (1.102, 2.277, 0.94, 12),
        (0.873, -0.476, 0.74, 20),
        (0.901, -0.449, 0.74, 9),
        (0.937, -0.498, 0.74, 0.65),
        (0.707, -0.29, 0.74, 8),
    ]:
        cup = tea.cups[int(z == 0.94)]
        cup.volume -= ml * 1e-6
        tea.emit(
            np.array([x, y, z + 0.058]), np.array([0.0, 0.0, -0.2]), ml * 1e-6, cup.name
        )
    action = e.normalize(e.d.ctrl)
    for _ in range(55):
        e.step(action)
        balance(tea)
    assert t.active and n.active and tea.pools and not tea.air
    poses = e.d.qpos.copy()
    before = t.peak.copy()
    previous = np.inf
    for hours in [0, 1, 6, 12, 24]:
        if hours == 24:
            p.on_key(None, glfw.KEY_X, 0, glfw.PRESS, glfw.MOD_SHIFT)
        else:
            while tea.drying.skipped < 3600 * hours:
                p.on_key(None, glfw.KEY_X, 0, glfw.PRESS, 0)
        assert tea.drying.skipped == 3600 * hours
        balance(tea)
        np.testing.assert_array_equal(e.d.qpos, poses)
        np.testing.assert_array_equal(t.peak, before)
        for w in (t, n):
            np.testing.assert_allclose(
                w.piece.mass, w.piece.dry_mass + 1000 * w.water.sum()
            )
        remaining = sum(q[3] for q in tea.pools)
        assert remaining < previous
        previous = remaining
        print(
            hours,
            "h, surfaces / towel / napkin / vapor mL",
            np.round(
                np.array([remaining, t.water.sum(), n.water.sum(), tea.drying.vapor])
                * 1e6,
                3,
            ),
            flush=True,
        )
        if r:
            views(hours)
    assert not tea.pools and not t.active and not n.active and tea.drying.marks
    if r:
        head = Camera()
        head.sensor = "head"
        sensor = r.ctx.simple_framebuffer((640, 360))
        r.draw(head, sensor, reuse_shadows=True)
        snapshot(sensor, "outputs/drying/head.png")
        before = np.frombuffer(sensor.read(), np.uint8).astype(int)
        original = tea.drying.marks
        try:
            tea.drying.marks = []
            r.draw(head, sensor, reuse_shadows=True)
            change = abs(before - np.frombuffer(sensor.read(), np.uint8)).reshape(-1, 3)
            pixels = (change.max(axis=1) > 4).sum()
            print("Head pixels affected by residue", pixels, flush=True)
            assert pixels > 10
        finally:
            tea.drying.marks = original
    p.reset(cloth=True)
    assert (
        not e.tea.drying.marks and not e.tea.drying.vapor and not e.tea.drying.skipped
    )
    assert not e.tea.linens["towel"].peak.any()
    if r:
        for name in ("wood", "counter"):
            frames = [
                np.asarray(Image.open(f"outputs/drying/{name}-{hour}.png"), float)
                for hour in ("clean", 0, 12, 24)
            ]
            for a, b in zip(frames, frames[1:] + frames[:1], strict=True):
                assert (abs(a - b).max(axis=2) > 6).sum() > 100


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--views", action="store_true")
    args = parser.parse_args()
    Path("outputs/drying").mkdir(parents=True, exist_ok=True)
    with Apartment(look_at_table=True) as env:
        check(env)
        play = Playback(env, "busy", 18)
        if args.views:
            _, ctx = window(False)
            try:
                age(env, play, Renderer(ctx, env, (1440, 960)))
            finally:
                ctx.release()
                glfw.terminate()
        else:
            age(env, play)
