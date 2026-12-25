"""Controlled tea and water exposures, rendered with the apartment shader."""

import sys
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from faucet_check import verify
from realtime import Apartment, Playback, Renderer, snapshot, window


def show(e, render):
    play = Playback(e, "busy", 18, household=True)
    for _ in range(14):
        play.step()
    d, t = e.d, e.tea
    w = t.paper

    if render:
        folder = Path("outputs/receipts")
        folder.mkdir(exist_ok=True, parents=True)
        _, ctx = window(False)
        r = Renderer(ctx, e, (1440, 960))
        out = ctx.simple_framebuffer(r.size)
        cam = play.camera
        cam.sensor = None
        cam.target = d.body("receipt").xpos.copy()
        cam.eye = cam.target + [-0.066, -0.144, 0.318]
        cam.mm = 41

    def capture(tag):
        if render:
            r.draw(cam, out)
            snapshot(out, folder / f"{tag}.png")
            assert ctx.error == "GL_NO_ERROR"

    capture("before")
    for clear, k, offset, ul in [
        (True, 6, -0.012, 48),
        (False, 2, 0.019, 64),
        (False, 3, 0.012, 32),
        (False, 4, 0.001, 11),
    ]:
        bid = w.ids[k]
        pos = d.xpos[bid] + offset * d.xmat[bid, ::3]
        assert w.crossing(pos + [0, 0, 0.01], pos - [0, 0, 0.01]) is not None
        for _ in range(3):
            amount = ul * 1e-9
            if clear:
                t.tap.emitted += amount
            else:
                t.cups[0].volume -= amount
            t.emit(
                pos + [0, 0, 0.01],
                np.array([0.0, 0.0, -1.0]),
                amount,
                ("test", "rinse") if clear else "cup",
            )
            play.step()
        verify(e)
        if clear:
            assert w.rinse.sum() > 0 and not w.peak.any(), (w.rinse.sum(), w.peak.max())
    for _ in range(22):
        play.step()
    verify(e)
    print("retained µL", w.water.sum() * 1e9, "clear", w.rinse.sum() * 1e9, flush=True)
    assert w.water.max() <= w.capacity and w.peak.max() > 0
    assert np.all(w.water >= w.rinse - 1e-24)
    np.testing.assert_allclose(w.load.sum(), 1000 * w.water.sum())
    assert min(e.m.jnt_stiffness[w.folds]) < 0.00031
    capture("wet")
    peak = w.peak.copy()
    t.dry(7200)
    verify(e)
    assert not w.active and not w.load.any()
    np.testing.assert_array_equal(w.peak, peak)
    np.testing.assert_allclose(e.m.jnt_stiffness[w.folds], 0.00031)
    capture("dried")
    e.reset(seed=3, options={"mess": "busy", "layout": 1})
    old = e.tea.paper
    assert sum(b.mark.any() for b in e.tea.boards) == 1
    assert not any(b.active for b in e.tea.boards)
    assert old.damp.any() and not old.active and not old.load.any()
    verify(e)
    if render:
        cam.target = d.body("receipt").xpos.copy()
        cam.eye = cam.target + [-0.066, -0.144, 0.318]
        capture("old-ring")
        ctx.release()
        glfw.terminate()


def pool(e):
    e.reset(seed=3, options={"mess": "tidy"})
    d, t = e.d, e.tea
    w = t.paper
    assert not w.texture().any()
    q = d.joint("free_receipt").qpos
    q[:] = [0.99, -0.18, 0.80, 1, 0, 0, 0]
    mj.mj_forward(e.m, d)
    amount = 2e-7
    t.cups[0].volume -= amount
    t.deposit(np.array([0.99, -0.18, 0.74]), amount)
    t.step(d, evaporation=False)
    assert not w.active
    q[2] = 0.7402
    mj.mj_forward(e.m, d)
    for _ in range(20):
        t.step(d, evaporation=False)
        verify(e)
    print("from surface µL", w.water.sum() * 1e9)
    assert 0 < w.water.sum() <= amount
    q[2] = 0.80
    mj.mj_forward(e.m, d)
    initial = w.water.sum()
    extent = (w.water > 1e-14).sum()
    for _ in range(24):
        t.step(d, evaporation=False)
    np.testing.assert_allclose(initial, w.water.sum())
    assert (w.water > 1e-14).sum() > extent
    verify(e)


def tray(e):
    from tray_flow import BASE

    e.reset(seed=3, options={"mess": "tidy"})
    d, t = e.d, e.tea
    w = t.paper
    q = d.joint("free_receipt").qpos
    q[:3] = t.tray.center + t.tray.rot[:, 2] * (BASE + w.skin)
    q[3:] = d.body("tray").xquat
    mj.mj_forward(e.m, d)
    for clear in [True, False]:
        volume = 4e-7
        t.tray.deposit(np.zeros(2), volume, clear)
        if clear:
            t.tap.emitted += volume
        else:
            t.cups[0].volume -= volume
    for _ in range(10):
        t.tap.absorbed += t.tray.mop(t.absorbents)
        w.wick()
        verify(e)
    assert w.peak.any() and w.rinse.sum() > 0
    np.testing.assert_allclose(w.rinse.sum() * 2, w.water.sum())
    print("from tray µL", w.water.sum() * 1e9)


def faucet(e):
    from faucet import NOZZLE, TRAVEL

    e.reset(seed=3, options={"tap": 0.45})
    d, t = e.d, e.tea
    d.joint("mixer").qpos[0] = 0.45 * TRAVEL
    d.joint("free_receipt").qpos[:3] = [*NOZZLE[:2], 0.975]
    mj.mj_forward(e.m, d)
    for _ in range(22):
        t.tap.step(e.m, d, t)
        t.paper.wick()
        verify(e)
    assert t.tap.caught and not t.paper.peak.any()
    assert t.tap.absorbed > 0 and t.paper.water.max() <= t.paper.capacity
    np.testing.assert_allclose(t.tap.absorbed, t.paper.rinse.sum(), atol=1e-15)
    print("from tap µL", t.tap.absorbed * 1e9)


if __name__ == "__main__":
    with Apartment(look_at_table=True) as e:
        show(e, "--render" in sys.argv)
        pool(e)
        tray(e)
        faucet(e)
