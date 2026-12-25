"""Check lever registration and shadows without relying on the commanded flow."""

from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from backsplash import LAMPS
from faucet import NOZZLE, PIVOT, TRAVEL
from faucet_check import setup, views
from mixer import GRIP, SCREEN, fixture, handle
from realtime import Apartment, Camera, Renderer, snapshot, window


def inspect(e):
    setup(e)
    views(e, "satin")
    m, d = e.m, e.d
    i = m.geom("mixer_stem").id
    stem, _ = handle(m, i)
    v, _ = fixture()
    assert np.isfinite(v).all()
    np.testing.assert_allclose(np.linalg.norm(v[:, 3:6], axis=1), 1.0, atol=1e-5)
    screen = v[v[:, 6] == SCREEN, :3]
    np.testing.assert_allclose(
        screen.min(0)[:2] + screen.max(0)[:2], NOZZLE[:2] * 2, atol=1e-6
    )
    assert screen[:, 2].min() > NOZZLE[2]
    grip = stem[stem[:, 6] == GRIP, :3]
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1280, 800))
        out = ctx.simple_framebuffer(r.size)
        c = Camera()
        c.eye = np.array([0.586, 2.39, 1.248])
        c.target = np.array([0.27, 2.79, 1.056])
        c.mm = 61
        c.task_lights = True
        # Sample the shadow of the stem from the nearest under-cabinet emitter.
        target = PIVOT + [0.0, 0.0, 0.078]
        k = np.argmin(abs(LAMPS[:, 0] - target[0]))
        source = LAMPS[k, :3]
        x, y = (
            240 * (0.5 + (target[:2] - source[:2]) / (3 * (source[2] - target[2])))
        ).astype(int)
        heights = []
        for a, label in [(0.0, "off"), (TRAVEL, "on"), (0.0, "return")]:
            d.joint("mixer").qpos[0] = a
            mj.mj_forward(m, d)
            axis = np.array([0, -np.sin(a), np.cos(a)])
            points = grip @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i]
            np.testing.assert_allclose(
                points[np.argmax((points - PIVOT) @ axis)],
                PIVOT + 0.0958 * axis,
                atol=1e-6,
            )
            r.draw(c, out)
            assert i in r.transfer.dynamic and ctx.error == "GL_NO_ERROR"
            snapshot(out, Path("outputs/faucet") / f"hinge-{label}.png")
            atlas = np.frombuffer(r.drape_depth.read(), "f").reshape(-1, 960)
            raw = atlas[680 + 240 * (k // 4) + y, 240 * (k % 4) + x]
            heights.append(source[2] - 1 / ((1 - raw) / 0.035 + raw / 1.1))
        print("Shadow heights", heights, flush=True)
        assert abs(heights[0] - target[2]) < 0.02
        assert heights[0] - heights[1] > 0.045
        assert abs(heights[2] - heights[0]) < 1e-5
    finally:
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    with Apartment(look_at_table=True) as e:
        inspect(e)
