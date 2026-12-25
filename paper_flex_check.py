"""Measure the free edge through a real open/close cycle and replay the hinge."""

from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from appliances import JOINTS, X
from grip_demo import encoder
from paper_flex import COLS, PIN, ROWS, Flex
from realtime import Apartment, Camera, Playback, Renderer, snapshot, window
from shopping_list import geometry, placement


def cycle(e):
    p = Playback(e, "busy", 18)
    p.on_key(None, glfw.KEY_F, 0, glfw.PRESS, 0)
    log = []
    for j in range(200):
        if j in (3, 88):
            p.on_key(None, glfw.KEY_F, 0, glfw.PRESS, glfw.MOD_SHIFT)
        p.step()
        joint = e.d.joint("doorChillR")
        log.append([joint.qpos[0], joint.qvel[0], *e.note_flex.offset])
        assert not e.d.warning.number.any()
    return np.array(log)


def check(log, layout):
    f = Flex(layout)
    base = geometry(layout)[0]

    def points(v):
        return v[: ROWS * COLS, :3].reshape(ROWS, COLS, 3)

    def lengths(v):
        return np.linalg.norm(np.diff(points(v), axis=0), axis=2)

    rest = lengths(base)

    def width(v):
        return np.linalg.norm(np.diff(points(v), axis=1), axis=2)

    across = width(base)
    lift = []
    for turn, w, *q in log:
        f.step(w, 0.02)
        if layout == 18:
            np.testing.assert_allclose(f.offset, q, atol=1.0e-10)
        v = base.copy()
        f.deform(v)
        np.testing.assert_array_equal(v[ROWS * COLS :], base[ROWS * COLS :])
        np.testing.assert_array_equal(points(v)[: PIN + 1], points(base)[: PIN + 1])
        assert points(v)[:, :, 1].max() < 2.123
        lift.append(
            [
                (points(base)[-1, :, 1] - points(v)[-1, :, 1]).max(),
                max(
                    np.max(abs(lengths(v) / rest - 1)),
                    np.max(abs(width(v) / across - 1)),
                ),
            ]
        )
    a = np.array(lift)
    print(
        layout,
        "max lift mm, tick, strain, final lift mm",
        1000 * a[:, 0].max(),
        a[:, 0].argmax(),
        a[:, 1].max(),
        1000 * a[-1, 0],
        flush=True,
    )
    return a


def film(e, log, peak):
    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1120, 840))
        out = ctx.simple_framebuffer(r.size)
        cam = Camera()
        key = "doorChillR"
        x, z, _ = placement(18)
        ff = encoder(out, "Shopping-list")
        try:
            for j, (turn, w, *q) in enumerate(log):
                if j > peak + 40:
                    break
                e.note_flex.step(w, 0.02)
                if j < peak - 30:
                    continue
                e.d.joint(key).qpos[0] = turn
                mj.mj_forward(e.m, e.d)
                body = e.d.body(key)
                a = body.xmat.reshape(3, 3)
                cam.target = body.xpos + a @ (np.array([X + x, 2.12, z]) - JOINTS[key])
                cam.eye = cam.target + a @ np.array([0.327, -0.217, 0.018])
                cam.mm = 40
                r.draw(cam, out)
                assert ctx.error == "GL_NO_ERROR"
                if j in (peak - 20, peak, peak + 35):
                    snapshot(out, Path("outputs/refrigerator") / f"flex-{j - peak}.png")
                ff.stdin.write(out.read())
        finally:
            ff.stdin.close()
            assert ff.wait() == 0
    finally:
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    import sys

    folder = Path("outputs/refrigerator")
    folder.mkdir(exist_ok=True, parents=True)
    with Apartment(look_at_table=True) as e:
        if "--replay" in sys.argv:
            log = np.load(folder / "swing.npy")
        else:
            log = cycle(e)
            np.save(folder / "swing.npy", log)
        assert log[:, 0].max() > 1.4 and abs(log[-1, 0]) < 0.001
        for layout in (18, 7, 3, 37):
            data = check(log, layout)
            assert data[:, 1].max() < 0.0001 and 0.005 < data[:, 0].max() < 0.05
            assert abs(data[-1, 0]) < 0.00002
            if layout == 18:
                peak = int(data[:, 0].argmax())
        if "--movie" in sys.argv:
            film(e, log, peak)
