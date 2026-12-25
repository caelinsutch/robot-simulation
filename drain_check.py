"""Compare the same measured rinse with a seated plate and after lift."""

import sys
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from faucet import TRAVEL
from faucet_check import verify
from grip_demo import encoder
from realtime import Apartment, Camera, Renderer, snapshot, window
from sink_runoff import CENTER


def restriction(e):
    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    j = e.d.joint("free_plate4")
    j.qpos[:] = [*CENTER, 0.770, 1, 0, 0, 0]
    mj.mj_forward(e.m, e.d)
    action = e.normalize(e.d.ctrl)
    for _ in range(12):
        e.step(action)
    seated = j.qpos.copy()
    print("Settled plate", seated, flush=True)
    drained = []
    for lift in (0.04, 0.001, 0):
        e.reset(seed=3, options={"mess": "busy", "layout": 18})
        j = e.d.joint("free_plate4")
        j.qpos[:] = seated
        j.qpos[2] += lift
        mj.mj_forward(e.m, e.d)
        tea = e.tea
        t = tea.tap
        basin = t.basin
        basin.clearances(e.d, tea.cups)
        for a in np.arange(12) * np.pi / 6:
            point = CENTER + 0.14 * np.array([np.cos(a), np.sin(a)])
            t.emitted += 10e-6
            assert not basin.deposit(point, 10e-6, True)
        basin.flow(tea, 1.2)
        verify(e)
        drained.append(t.drained)
        print(
            "lift mm",
            lift * 1000,
            "gap mm",
            basin.gap.min() * 1000,
            "drained mL",
            t.drained * 1e6,
            flush=True,
        )
        assert basin.depth.min() >= 0
    assert drained[0] > drained[1] > drained[2]
    assert drained[2] < 0.65 * drained[0]
    j.qpos[2] += 0.04
    mj.mj_forward(e.m, e.d)
    basin.clearances(e.d, tea.cups)
    assert np.isinf(basin.gap).all()
    basin.flow(tea, 1.2)
    verify(e)
    print("After lift mL", t.drained * 1e6, flush=True)
    assert t.drained > drained[0] * 0.95


def overflow(e, movie=False):
    e.reset(seed=3, options={"tap": 1.0, "mess": "slight", "layout": 7})
    e.d.joint("mixer").qpos[0] = TRAVEL
    j = e.d.joint("free_counter_cup")
    j.qpos[:] = [0.23, 2.54, 0.811, 1, 0, 0, 0]
    e.d.joint("free_plate4").qpos[:3] = [1.56, 2.66, 0.95]
    mj.mj_forward(e.m, e.d)
    tea = e.tea
    t = tea.tap
    tea.cups[1].pos = j.qpos[:3].copy()
    folder = Path("outputs/steel")
    folder.mkdir(exist_ok=True, parents=True)
    ff = None
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1440, 960))
        out = ctx.simple_framebuffer(r.size)
        cam = Camera()
        cam.eye = np.array([0.416, 2.247, 1.139])
        cam.target = np.array([0.23, 2.54, 0.819])
        cam.mm = 49
        if movie:
            ff = encoder(r, "Overflow")
        for i in range(175 if movie else 90):
            if i == 108:
                e.d.joint("mixer").qpos[0] = 0.0
                mj.mj_forward(e.m, e.d)
            t.step(e.m, e.d, tea)
            tea.step(e.d)
            verify(e)
            if i in (35, 74, 89, 174) or (ff and i % 2 == 0):
                r.draw(cam, out)
                if ff and i % 2 == 0:
                    ff.stdin.write(out.read())
                if i in (35, 74, 89, 174):
                    snapshot(out, folder / f"overflow-{i}.png")
                assert ctx.error == "GL_NO_ERROR"
        assert len(t.basin.gap[np.isfinite(t.basin.gap)]) > 32
        assert np.isfinite(tea.mesh()).all()
        assert t.basin.volume.min() > 0 and tea.drained > 0
        stored = sum(c.volume - c.initial for c in tea.cups)
        print(
            "mL in, retained, airborne, steel, drained, vapor",
            1e6
            * np.array(
                [
                    t.emitted,
                    stored,
                    t.airborne
                    + sum(p[2] for p in tea.air)
                    + sum(v for _, v in t.flight),
                    t.basin.volume.sum(),
                    t.drained + tea.drained,
                    t.basin.vapor.sum(),
                ]
            ),
        )
    finally:
        if ff:
            ff.stdin.close()
            assert ff.wait() == 0
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    with Apartment(look_at_table=True) as e:
        restriction(e)
        overflow(e, "--movie" in sys.argv)
