"""Exercise the same bounded forces and torques used by interactive cup dragging."""

import argparse
from pathlib import Path

import glfw
import numpy as np

from grip_demo import encoder
from realtime import Apartment, Playback, Renderer, snapshot, window
from tea import MAX_POOLS, Tea, fraction, is_rinse


def balance(tea):
    expected = sum(c.initial for c in tea.cups) + tea.tap.delivered
    actual = (
        sum(c.volume for c in tea.cups)
        + sum(p[2] for p in tea.air if not is_rinse(p[3]))
        + sum(p[3] for p in tea.pools)
        + tea.spoon.volume
        + tea.spoon.film.amount.sum()
        + sum(b.volume[0]+b.vapor[0] for b in tea.boards)
        + tea.tray.volume[0]
        + tea.tray.vapor[0]
        + tea.drained
        + tea.tap.basin.volume[0]
        + tea.tap.basin.vapor[0]
        + tea.drying.vapor
        + sum(w.water.sum() for w in tea.absorbents)
        - sum(w.rinse.sum() + w.rinse_vapor for w in tea.absorbents)
    )
    assert abs(actual - expected) < 1e-12, (expected, actual)
    assert all(
        0 <= c.volume <= (c.capacity if tea.tap.delivered else c.initial)
        for c in tea.cups
    )


def pour(p, name, record=None):
    e = p.env
    d = e.d
    bid = e.m.body(name).id
    cup = next(c for c in e.tea.cups if c.name == name)
    p.hold = e.normalize(d.ctrl)
    p.manual = True
    p.squeeze = True
    p.grab = bid, d.xpos[bid].copy(), (0, 0), np.zeros((3, 2))
    for k in range(180):
        p.cursor = (
            -np.clip((k - 33) * 4, 0, 114) + np.clip((k - 82) * 4, 0, 114),
            -np.clip((k - 6) * 6, 0, 144) + np.clip((k - 112) * 5, 0, 144),
        )
        if k == 158:
            p.grab = None
        p.step()
        balance(e.tea)
        for vessel in e.tea.cups:
            mass = e.m.body_mass[e.m.body(vessel.name).id]
            assert abs(mass - (0.397 + 1000 * vessel.volume)) < 1e-10
        if k == 34:
            assert cup.volume == cup.initial
        if k == 70:
            assert e.tea.air and e.tea.pools
            assert np.linalg.norm(cup.normal - [0, 0, 1]) < 0.025
        if record and k % 2 == 0:
            record(k)
    assert not e.tea.air and 0 < cup.volume < cup.initial * 0.8
    assert not d.warning.number.any()
    assert d.xmat[bid, 8] > 0.99
    assert all(pool[2] == (0.74 if name == "cup" else 0.94) for pool in e.tea.pools)
    print(name, round((cup.initial - cup.volume) * 1e6, 1), "mL spilled", flush=True)


def check(e):
    p = Playback(e, "slight", 7)
    pour(p, "counter_cup")
    p.reset()
    assert not e.tea.pools and not e.tea.air
    for axis in (-1, -0.8, 0, 0.8, 1):
        values = [fraction(h, axis) for h in np.linspace(-2.4, 2.4, 100)]
        assert min(np.diff(values)) >= -1e-12
        assert abs(values[0]) < 1e-10 and abs(values[-1] - 1) < 1e-10
    tea = Tea(e.d)
    for x, y in ((0.2, 2.54), (1.53, 0.02)):
        tea.emit(np.array([x, y, 1.0]), np.zeros(3), 0.00001, "cup")
    for _ in range(28):
        tea.step(e.d)
    assert tea.drained == 0.00001 and len(tea.pools) == 1 and tea.pools[0][2] == 0
    for i in range(60):
        tea.deposit(np.array([0.1 * i, 0.0, 0.74]), 1e-6)
    tea.deposit(np.array([1.0, 2.5, 0.94]), 1e-6)
    assert len(tea.pools) <= MAX_POOLS
    assert abs(sum(p[3] for p in tea.pools) + tea.drying.vapor - 71e-6) < 1e-12


def film(e):
    p = Playback(e)
    p.reset(cloth=True)
    c = p.camera
    c.eye = np.array([0.512, -1.09, 1.257])
    c.target = np.array([0.761, -0.537, 0.846])
    c.mm = 46
    _, ctx = window(False)
    r = Renderer(ctx, e, (1920, 1080))
    out = ctx.simple_framebuffer((1280, 720))
    ff = encoder(out, "Pour")

    def record(k):
        r.draw(c, out)
        assert ctx.error == "GL_NO_ERROR"
        ff.stdin.write(out.read())
        if k in (2, 68, 172):
            snapshot(out, f"outputs/Pour-{k}.png")

    try:
        pour(p, "cup", record)
    finally:
        ff.stdin.close()
        status = ff.wait()
        ctx.release()
        glfw.terminate()
    assert status == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--movie", action="store_true")
    args = parser.parse_args()
    Path("outputs").mkdir(exist_ok=True)
    with Apartment(look_at_table=True) as env:
        check(env)
        if args.movie:
            film(env)
        else:
            pour(Playback(env), "cup")
