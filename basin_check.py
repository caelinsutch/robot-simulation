"""Prescribed mug tilt over the right side of the steel basin."""

import sys
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from faucet_check import verify
from grip_demo import encoder
from realtime import Apartment, Camera, Renderer, snapshot, window
from sink_runoff import CENTER, X, Y

FOLDER = Path("outputs/basin")


def trial(e, draw=None):
    e.reset(seed=3, options={"mess": "tidy", "serving": 0.5})
    tea = e.tea
    basin = tea.tap.basin
    cup = tea.cups[1]
    j = e.d.joint("free_counter_cup")
    j.qpos[:3] = [0.52, 2.59, 1.055]
    cup.pos = j.qpos[:3].copy()
    for k in range(251):
        angle = -1.25 * np.sin(np.pi * min(k, 96) / 96) ** 2
        j.qpos[3:] = [np.cos(angle / 2), 0, np.sin(angle / 2), 0]
        mj.mj_forward(e.m, e.d)
        tea.step(e.d)
        if k == 70:
            assert basin.volume[0] > 40e-6 and tea.drained < 1e-6
        verify(e)
        assert basin.depth.min() >= 0
        if k in (50, 70, 100, 150, 250):
            print(
                k,
                basin.volume * 1e6,
                tea.drained * 1e6,
                basin.depth.max() * 1000,
                flush=True,
            )
        if draw and k % 2 == 0:
            draw(k)
    assert tea.drained > 1e-6 and basin.volume[0] > 1e-6
    assert basin.depth[0, X > 0].sum() > basin.depth[0, X < 0].sum()
    tea.dry(86400)
    verify(e)
    assert not basin.active and basin.stain.max() > 0
    if draw:
        draw("dry")
    # Add a measured clear pulse over the strongest stain.
    y, x = np.unravel_index(basin.stain.argmax(), basin.stain.shape)
    before = basin.stain.copy()

    tea.tap.emitted += 12e-6
    tea.tap.drained += basin.deposit(CENTER + [X[y, x], Y[y, x]], 12e-6, True)
    basin.flow(tea, 0.3)
    verify(e)
    assert basin.stain[y, x] < before[y, x]
    assert np.any((basin.stain == before) & (before > 0))
    e.reset(seed=3)
    assert not e.tea.tap.basin.texture().any()


def movie(e):
    FOLDER.mkdir(parents=True, exist_ok=True)
    _, ctx = window(False)
    ff = None
    try:
        r = Renderer(ctx, e, (1280, 800))
        out = ctx.simple_framebuffer(r.size)
        cam = Camera()
        cam.eye = np.array([0.52, 1.99, 1.66])
        cam.target = np.array([0.286, 2.54, 0.82])
        cam.mm = 42
        ff = encoder(out, "Basin-flow")

        def draw(k):
            r.draw(cam, out)
            assert ctx.error == "GL_NO_ERROR"
            if k in (0, 50, 70, 100, 150, 250, "dry"):
                snapshot(out, FOLDER / f"steel-{k}.png")
            if k != "dry":
                ff.stdin.write(out.read())

        trial(e, draw)
    finally:
        if ff:
            ff.stdin.close()
            assert ff.wait() == 0
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    with Apartment(look_at_table=True) as e:
        (movie if "--movie" in sys.argv else trial)(e)
