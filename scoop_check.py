"""Check the live guided dip and recovery without modifying the spoon pose."""

import argparse
from pathlib import Path

import glfw
import numpy as np

from realtime import Apartment, Playback, Renderer, snapshot, window
from spoonful import FULL, section
from tea_check import balance


def transfer(e):
    """Isolate an incoming bead from other dynamics in the counter mug."""
    from spoonful import catch
    from tea import UP

    e.reset(seed=3)
    d = e.d
    mug = e.tea.cups[1]
    center = d.body(mug.name).xpos
    high = center + 0.07 * UP
    miss = np.array([0.06, 0, 0])
    amount = FULL / 2
    assert catch([mug], d, high + miss, center + miss, amount, 1.0) == amount
    assert mug.volume == mug.initial
    assert catch([mug], d, high, center, amount, 1.0) == 0
    assert abs(mug.volume - mug.initial - amount) < 1.0e-14
    assert abs(mug.clear * mug.volume - amount) < 1.0e-14
    spoon = e.tea.spoon
    spoon.volume = amount
    spoon.weight(e.m, d)
    free = e.m.joint("free_teaspoon").dofadr[0]
    np.testing.assert_allclose(
        d.qfrc_applied[free : free + 3], -9810 * amount * UP, atol=1e-12
    )
    assert np.linalg.norm(d.qfrc_applied[free + 3 : free + 6]) > 0
    e.reset(seed=3)
    assert not e.tea.spoon.volume and e.tea.spoon.water is None


def probe(e, back, record=None, reveal=None):
    p = Playback(e)
    p.on_key(None, glfw.KEY_S, 0, glfw.PRESS, glfw.MOD_SHIFT if back else 0)
    d = e.d
    tea = e.tea
    assert section(np.array([0, 0, -1]))[2] == 0
    assert section(np.array([0, 0, 1]))[2] == FULL
    peak = 0
    airborne = 0
    tilt = lift = 0.0
    for k in range(335):
        p.step()
        if tea.air:
            airborne += 1
        vol = tea.spoon.volume * 1e6
        peak = max(peak, vol)
        if tea.spoon.water is not None:
            assert np.ptp(tea.spoon.water[:, :3] @ tea.spoon.normal) < 1.0e-6
            tilt = max(tilt, np.linalg.norm(tea.spoon.normal[:2]))
        lift = max(lift, tea.cups[0].displaced)
        if k == 260:
            assert len(tea.pools) == int(not back)
            assert tea.spoon.film.amount.sum() > 1.0e-9
        if k == 165:
            print(e.robot, "carried mL", vol, flush=True)
            assert vol > 0.16 and d.body("teaspoon").xpos[2] > 0.87
        balance(tea)
        if record and k % 2 == 0:
            record(p.camera, k)
    print(
        e.robot,
        back,
        "peak mL",
        peak,
        "in flight ticks",
        airborne,
        "pools",
        len(tea.pools),
        flush=True,
    )
    print("max slope, displacement mL", tilt, lift * 1e6, flush=True)
    assert tilt > 0.005 and lift > 1e-7 and not tea.cups[0].displaced
    assert p.guided_spoon is None and not d.warning.number.any()
    assert airborne and not tea.air and not tea.spoon.volume
    assert abs(d.body("teaspoon").xpos[2] - 0.74) < 0.002
    print(
        "coating and pools, microlitres",
        tea.spoon.film.amount.sum() * 1e9,
        [t[3] * 1e9 for t in tea.pools],
        flush=True,
    )
    assert len(tea.pools) == 1 + int(not back)
    assert 1e-10 < tea.pools[-1][3] < 1.0e-8
    if not back:
        assert tea.pools[0][3] > 0.15e-6
    if reveal:
        point = tea.pools[-1][:3].copy()
        b = d.body("teaspoon")
        for _ in range(11):
            b.xfrc_applied[2] = 0.405
            e.step(p.hold)
            balance(tea)
        b.xfrc_applied[:] = 0
        assert b.xpos[2] > 0.791
        p.camera.target = point
        p.camera.eye = point + [0.033, -0.043, 0.079]
        p.camera.mm = 83
        reveal(p.camera, "wet")
    tea.dry(12 * 3600)
    if reveal:
        assert any(
            np.linalg.norm(np.asarray(mark[:3]) - point) < 0.001
            for mark in tea.drying.marks
        )
        assert not tea.pools
        reveal(p.camera, "dry")
    balance(tea)
    assert not tea.spoon.film.amount.any()


def film(e, close=False):
    from grip_demo import encoder

    _, ctx = window(False)
    ff = None
    try:
        r = Renderer(ctx, e, (1440, 960))
        out = ctx.simple_framebuffer(r.size)
        if close:

            def reveal(cam, name):
                r.draw(cam, out)
                assert ctx.error == "GL_NO_ERROR"
                snapshot(out, f"outputs/flatware/print-{name}.png")

            probe(e, True, reveal=reveal)
            return
        ff = encoder(out, "Spoonful")

        def record(cam, k):
            r.draw(cam, out)
            assert ctx.error == "GL_NO_ERROR"
            if k in (0, 90, 136, 170, 198, 202, 220, 330):
                snapshot(out, f"outputs/flatware/dip-{k}.png")
            ff.stdin.write(out.read())

        probe(e, False, record)
    finally:
        ctx.release()
        glfw.terminate()
        if ff:
            ff.stdin.close()
            assert ff.wait() == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--movie", action="store_true")
    parser.add_argument("--close", action="store_true")
    parser.add_argument("--back", action="store_true")
    parser.add_argument("--robot", default="taku")
    args = parser.parse_args()
    Path("outputs/flatware").mkdir(parents=True, exist_ok=True)
    with Apartment(look_at_table=True, robot=args.robot) as e:
        transfer(e)
        if args.movie or args.close:
            film(e, args.close)
        else:
            probe(e, args.back)
