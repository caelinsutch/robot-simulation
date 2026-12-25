"""Fill from the sink, then lift and tip with the interactive plate control."""

import sys
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from faucet_check import verify
from grip_demo import encoder
from realtime import Apartment, Camera, Playback, Renderer, snapshot, window
from tea import is_rinse

FOLDER = Path("outputs/dishes")


def counter_view(e, center):
    FOLDER.mkdir(exist_ok=True, parents=True)
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1440, 960))
        out = ctx.simple_framebuffer(r.size)
        cam = Camera()
        cam.eye = center + [0.14, -0.34, 0.17]
        cam.target = center
        cam.mm = 40

        def capture(name):
            r.draw(cam, out)
            snapshot(out, FOLDER / f"counter-{name}.png")
            assert ctx.error == "GL_NO_ERROR"
            return np.frombuffer(out.read(), np.uint8).reshape(-1, 3).astype(int)

        wet = capture("wet")
        pools = e.tea.clear_pools
        e.tea.clear_pools = []
        bare = capture("bare")
        e.tea.clear_pools = pools
        changed = np.count_nonzero(abs(wet - bare).max(axis=1) > 5)
        print("clear counter puddle pixels", changed, flush=True)
        assert changed > 500
    finally:
        ctx.release()
        glfw.terminate()


def routes(e):
    """Prescribe a pour to isolate the receiving surfaces and cloth."""
    for x, y, top in [
        (-0.84, 2.53, 0.94),
        (0.79, 0.28, 0.74),
        (-0.84, 2.237, 0.0),
        (-0.84, 2.53, "towel"),
    ]:
        e.reset(seed=3, options={"mess": "busy", "layout": 18})
        t = e.tea.tap
        b = e.m.body("plate4").id
        j = e.d.joint("free_plate4")
        j.qpos[:] = [x, y, 1.14, 1, 0, 0, 0]
        mj.mj_forward(e.m, e.d)
        t.emitted = 64e-6
        assert not t.dishes.rinse(e.m, e.d, b, np.array([x, y, 1.147]), t.emitted)
        towel = e.tea.linens["towel"]
        if top == "towel":
            towel.piece.p[:, :2] = (towel.node_uv - 0.5) * towel.span + [x + 0.15, y]
            towel.piece.p[:, 2] = 0.949
        for k in range(90):
            a = min(0.31, k * 0.012)
            j.qpos[3:] = [np.cos(a / 2), 0, np.sin(a / 2), 0]
            mj.mj_forward(e.m, e.d)
            t.step(e.m, e.d, e.tea)
            e.tea.step(e.d)
            verify(e)
            assert np.isfinite(e.tea.mesh()).all()
            assert not e.tea.pools and not e.tea.drying.marks
        landed = sum(q[3] for q in e.tea.clear_pools if q[2] == top)
        print(top, "mL deposited, absorbed", landed * 1e6, t.absorbed * 1e6, flush=True)
        if top == "towel":
            assert t.absorbed > 1e-6 and not towel.peak.any()
            np.testing.assert_allclose(
                towel.rinse.sum() + towel.rinse_vapor, t.absorbed, atol=1e-14
            )
        else:
            assert landed > 1e-6 and not t.drained
            if top == 0.94:
                pool = max(e.tea.clear_pools, key=lambda q: q[3])
                counter_view(e, pool[:3].copy())
                towel.piece.p[:, :2] = (towel.node_uv - 0.5) * towel.span + pool[:2]
                towel.piece.p[:, 2] = 0.942
                t.absorbed += towel.mop(e.tea.clear_pools, clear=True)
                assert t.absorbed > 0 and not towel.peak.any()
        e.tea.dry(48 * 3600)
        verify(e)
        assert not e.tea.clear_pools and not e.tea.drying.marks
    e.reset(seed=3)
    assert not e.tea.clear_pools and not e.tea.tap.dishes.outflow.any()


def pour(e, draw=None):
    p = Playback(e)
    p.on_key(None, glfw.KEY_I, 0, glfw.PRESS, 0)
    t = e.tea.tap
    for k in range(94):
        if k in (4, 66):
            p.on_key(None, glfw.KEY_K, 0, glfw.PRESS, glfw.MOD_SHIFT)
        p.step()
        verify(e)
    assert not t.flight and t.dishes.volume > 0.00010
    p.squeeze = True
    p.pads = {}
    p.select((640, 360), (1280, 720))
    b = e.m.body("plate4").id
    assert p.grab is not None and p.grab[0] == b
    before = t.drained
    peak = 0.0
    for i in range(150):
        dx = np.clip((i - 31) * 1.6, 0, 131)
        dy = -np.clip(i * 9, 0, 183)
        p.cursor = (640 + dx, 360 + dy)
        p.step()
        verify(e)
        flying = sum(q[2] for q in e.tea.air if is_rinse(q[3]))
        if i == 30:
            assert t.dishes.volume > 0.00012 and flying == 0.0
        if i % 15 == 0:
            print(
                i,
                e.d.xpos[b],
                e.d.xmat[b, 2],
                np.round(np.array([t.dishes.volume, flying, t.drained]) * 1e6, 3),
                flush=True,
            )
        peak = max(peak, flying)
        if draw and i % 2 == 0:
            draw(i)
    assert peak > 1e-6 and t.basin.volume[1] > 1e-6
    # Let the sheet already on the steel run off with the plate held still.
    t.basin.flow(e.tea, 8.0)
    verify(e)
    assert t.drained - before > 0.00008
    assert not e.tea.clear_pools and e.d.xpos[b, 2] > 0.89
    print("Peak airborne mL", peak * 1e6, flush=True)


def movie(e):
    FOLDER.mkdir(exist_ok=True, parents=True)
    _, ctx = window(False)
    ff = None
    try:
        r = Renderer(ctx, e, (1440, 960))
        out = ctx.simple_framebuffer(r.size)
        cam = Camera()
        cam.eye = np.array([0.59, 2.08, 1.214])
        cam.target = np.array([0.284, 2.53, 0.861])
        cam.mm = 44
        ff = encoder(out, "Plate-pour")

        def draw(i):
            r.draw(cam, out)
            assert ctx.error == "GL_NO_ERROR"
            if i in (0, 30, 48, 60, 70, 78, 94, 120, 148):
                snapshot(out, FOLDER / f"pour-{i}.png")
            ff.stdin.write(out.read())

        pour(e, draw)
    finally:
        if ff:
            ff.stdin.close()
            assert ff.wait() == 0
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    with Apartment(look_at_table=True) as e:
        if "--routes" in sys.argv:
            routes(e)
        elif "--movie" in sys.argv:
            movie(e)
        else:
            pour(e)
