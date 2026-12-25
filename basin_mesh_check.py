"""Matched close-ups of the rolled steel rim and slotted basket."""

import sys
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from faucet_check import verify
from realtime import Apartment, Camera, Renderer, snapshot, window
from steel_sink import BASKET, DECK, ORIGIN, SLOTS, WELL, BasketFilm, fixture


def check_geometry():
    v, f = fixture()
    assert np.isfinite(v).all()
    np.testing.assert_allclose(np.linalg.norm(v[:, 3:6], axis=1), 1.0, atol=1e-6)
    a, b, c = v[f, :3].transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    assert (np.sum(n * v[f, 3:6].mean(1), axis=1) > 0).all()
    # Independent vertical ray through every slot and every metal bridge.
    valid = abs(n[:, 2]) > 1e-14
    p = a[valid]
    u = b[valid] - p
    w = c[valid] - p
    tags = v[f[valid, 0], 6]
    for k in range(2 * SLOTS):
        theta = (k + 0.07) * np.pi / SLOTS
        dx, dy = (
            ORIGIN[:2] + 0.024 * np.array([np.cos(theta), np.sin(theta)]) - p[:, :2]
        ).T
        i = (dx * w[:, 1] - dy * w[:, 0]) / n[valid, 2]
        j = (dy * u[:, 0] - dx * u[:, 1]) / n[valid, 2]
        heights = np.where(
            (i >= 0) & (j >= 0) & (i + j <= 1),
            p[:, 2] + i * u[:, 2] + j * w[:, 2],
            -np.inf,
        )
        hit = np.argmax(heights)
        assert np.isfinite(heights[hit])
        assert tags[hit] == (BASKET if k % 2 else WELL)
    print(SLOTS, "slots and bridges verified")


def check_film():
    film = BasketFilm()
    drained = 0.0
    for _ in range(24):
        drained += film.advance(2e-6)
    assert 0.00045 < film.depth < 0.00065
    for t in (0.02, 0.15, 0.6):
        mesh = film.surface(t, 1.0)
        a, b, c = mesh.reshape(-1, 3, 8)[:, :, :3].transpose(1, 0, 2)
        area = np.cross(b - a, c - a)[:, 2] / 2
        height = (a[:, 2] + b[:, 2] + c[:, 2]) / 3 - DECK
        assert np.min(height) > 0
        np.testing.assert_allclose(area @ height, film.volume, atol=1e-14)
    print("Full-flow depth mm", film.depth * 1000, "held mL", film.volume * 1e6)
    drained += film.advance(0.0)
    assert 0 < film.volume < 1e-6
    drained += film.advance(0.0, 0.08)
    assert film.volume == 0.0
    np.testing.assert_allclose(drained, 48e-6, atol=1e-14)


def views(e, label):
    folder = Path("outputs/steel")
    folder.mkdir(exist_ok=True, parents=True)
    e.reset(seed=3, options={"mess": "slight", "layout": 7})
    # Clear the basin while retaining water spots on the walls.
    e.d.joint("free_plate4").qpos[:3] = [1.56, 2.66, 0.95]
    mj.mj_forward(e.m, e.d)
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1440, 960))
        out = ctx.simple_framebuffer(r.size)
        c = Camera()

        def capture(name, eye, target, mm):
            c.eye = np.array(eye)
            c.target = np.array(target)
            c.mm = mm
            r.draw(c, out)
            snapshot(out, folder / f"{label}-{name}.png")
            assert ctx.error == "GL_NO_ERROR"

        close = [(0.29, 2.374, 1.026), (0.23, 2.53, 0.762), 57]
        wide = [(0.64, 1.84, 1.62), (0.23, 2.53, 0.92), 32]
        capture("wide", *wide)
        capture("corner", (0.736, 2.18, 1.123), (0.521, 2.332, 0.921), 56)
        capture("drain", *close)
        e.tea.tap.setting = 1.0
        action = e.normalize(e.d.ctrl)
        for _ in range(52):
            e.step(action)
            verify(e)
        print(
            "Jet end",
            e.tea.tap.jet_end,
            "drained mL",
            1e6 * e.tea.tap.drained,
            flush=True,
        )
        assert e.tea.tap.drained > 50e-6
        capture("flow", *close)
        capture("running", *wide)
        e.d.qpos[:7] = [0.24, 1.55, 0, 0.70710678, 0, 0, 0.70710678]
        e.d.joint("head_yaw_joint").qpos[0] = 0
        e.d.joint("head_pitch_joint").qpos[0] = 0.21
        mj.mj_forward(e.m, e.d)
        c.sensor = "head"
        head = ctx.simple_framebuffer((640, 360))
        r.draw(c, head)
        snapshot(head, folder / f"{label}-head.png")
        assert ctx.error == "GL_NO_ERROR"
    finally:
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    check_geometry()
    check_film()
    with Apartment(look_at_table=True) as e:
        views(e, sys.argv[1] if len(sys.argv) > 1 else "after")
