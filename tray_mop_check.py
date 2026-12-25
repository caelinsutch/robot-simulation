"""Conserve mixed tray spills during contact, wicking, lifting and drying."""

import sys
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from faucet_check import verify
from grip_demo import encoder
from realtime import Apartment, Camera, Renderer, snapshot, window
from tray_flow import BASE, X

OUT = Path("outputs/tray")


def stage(e):
    e.reset(seed=3, options={"mess": "busy", "layout": 18, "cloth": True})
    e.d.joint("object_pose").qpos[:3] = [1.01, 0.024, 0.766]
    mj.mj_forward(e.m, e.d)
    t = e.tea
    t.tray.pose(e.d)
    return t


def test_drop(e, film):
    t = stage(e)
    action = e.normalize(e.d.ctrl)
    for _ in range(14):
        e.step(action)
    tray = t.tray
    cloth = t.cloth
    piece = cloth.piece
    for x, y, volume in [(-0.032, -0.04, 11e-6), (0.022, 0.031, 4e-6)]:
        t.cups[0].volume -= volume
        t.emit(
            tray.center + tray.rot @ np.array([x, y, 0.062]), np.zeros(3), volume, "cup"
        )
    for _ in range(10):
        e.step(action)
    assert tray.volume[0] > 14.9e-6 and not cloth.active
    local = piece.p - piece.p.mean(0)
    local[:, 2] += 0.093 + 0.18 * local[:, 0]
    piece.p[:] = tray.center + local @ tray.rot.T
    piece.prev[:] = piece.p
    piece.sleep = None
    if film:
        _, ctx = window(False)
        r = Renderer(ctx, e, (1120, 840))
        out = ctx.simple_framebuffer(r.size)
        ff = encoder(out, "Tray-napkin")
        c = Camera()
        c.eye = np.array([0.24, -0.297, 1.169])
        c.target = tray.center + [0.0, 0.0, 0.058]
        c.mm = 46
    try:
        for j in range(98):
            if j == 40:
                piece.grab = piece.n // 2
                start = piece.p[piece.grab].copy()
            if j >= 40:
                piece.target[:] = start + np.array([-0.035, -0.054, 0.305]) * (
                    0.5 - 0.5 * np.cos(np.pi * min(1.0, (j - 40) / 46))
                )
            e.step(action)
            verify(e)
            np.testing.assert_allclose(
                piece.mass, piece.dry_mass + 1000 * cloth.water.sum(), atol=1.0e-10
            )
            if j in (0, 6, 18, 39, 70, 97):
                print(
                    j,
                    "height",
                    piece.p[:, 2].min(),
                    "mL",
                    1e6 * cloth.water.sum(),
                    "left",
                    1e6 * tray.volume[0],
                    flush=True,
                )
            if j == 0:
                assert not cloth.active
            if j == 86:
                detached = cloth.water.sum()
            if j == 39:
                assert cloth.water.sum() > 5e-6
            if film and j % 2 == 0:
                follow = 0.5 - 0.5 * np.cos(np.pi * np.clip((j - 40) / 46, 0, 1))
                c.target = (
                    tray.center
                    + [0.0, 0.0, 0.04]
                    + follow * np.array([-0.027, -0.114, 0.138])
                )
                c.mm = 43 - 12 * follow
                r.draw(c, out)
                assert ctx.error == "GL_NO_ERROR"
                ff.stdin.write(out.read())
                if j in (0, 18, 38, 80, 96):
                    snapshot(out, OUT / f"mop-{j}.png")
        assert not e.d.warning.number.any()
        assert piece.p[:, 2].min() > 0.79 and cloth.water.sum() <= detached
        t.dry(3600 * 48)
        verify(e)
        assert not cloth.active and cloth.peak.any()
        if film:
            r.draw(c, out)
            snapshot(out, OUT / "mop-dry.png")
    finally:
        if film:
            ff.stdin.close()
            assert ff.wait() == 0
            ctx.release()
            glfw.terminate()


def folds(e):
    t = stage(e)
    tray = t.tray
    # Test an inclined frame independently of gravity and flow.
    turn = 0.28
    e.d.joint("free_tray").qpos[:] = [
        0.75,
        0.09,
        0.91,
        np.cos(turn / 2),
        np.sin(turn / 2),
        0.0,
        0.0,
    ]
    mj.mj_forward(e.m, e.d)
    tray.pose(e.d)
    for cloth in t.linens.values():
        p = cloth.piece
        xy = p.rest[:, :2] - p.rest[:, :2].mean(0)
        local = np.column_stack([xy, np.full(len(xy), BASE + p.skin)])
        local[xy[:, 0] > 0, 2] += 0.021
        p.p[:] = tray.center + local @ tray.rot.T
    left = (X < -0.028) & (X > -0.06)
    right = (X > 0.028) & (X < 0.06)
    tray.depth[0, :, :] = 0.000012 * (left | right)
    tray.depth[1] = tray.depth[0] * 0.5
    tray.active = True
    tea, rinse = tray.volume
    t.cups[0].volume -= tea
    t.tap.emitted += rinse
    initial = tray.depth.copy()

    def clear():
        for w in t.linens.values():
            w.water.fill(0.0)
            w.rinse.fill(0.0)
        tray.depth[:] = initial
        tray.active = True

    for w in t.linens.values():
        w.water.fill(w.capacity)
        assert tray.mop([w]) == 0
        np.testing.assert_array_equal(tray.depth, initial)
        clear()
        tray.mop([w])
        assert w.water.sum() > 0
        np.testing.assert_array_equal(tray.depth[:, right], initial[:, right])
        clear()
    tray.mop(reversed(list(t.linens.values())))
    taken = [w.water.copy() for w in t.linens.values()]
    clear()
    t.tap.absorbed += tray.mop(t.linens.values())
    for w, a in zip(t.linens.values(), taken, strict=True):
        np.testing.assert_allclose(w.water, a, atol=1e-22)
        np.testing.assert_allclose(w.rinse, w.water / 3, atol=1e-22)
        assert w.water.max() <= w.capacity
        w.wick([])
        assert w.peak.any()
        np.testing.assert_allclose(
            w.piece.node_mass.sum(), w.piece.dry_mass + w.water.sum() * 1000, rtol=1e-6
        )
    np.testing.assert_array_equal(tray.depth[:, right], initial[:, right])
    assert np.all(tray.depth >= 0)
    assert tray.depth[:, left].sum() < initial[:, left].sum() * 0.12
    verify(e)
    print(
        "Saturation, mixed water, raised fold, node load and order independence passed",
        flush=True,
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    with Apartment(look_at_table=True) as env:
        folds(env)
        test_drop(env, "--movie" in sys.argv)
