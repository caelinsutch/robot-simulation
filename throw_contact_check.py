"""Drop a loose pillow on a gathered throw and pull the near hem."""

import sys
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from folds import crossings
from grip_demo import encoder
from realtime import Apartment, Camera, Renderer, snapshot, window


def balance():
    """Place a fold under the filling and compare both sides of the load."""
    from welt_check import contact

    for robot in ("taku", "so101", "piper"):
        with Apartment(look_at_table=True, robot=robot) as e:
            e.reset(seed=3, options={"mess": "busy", "layout": 18})
            f, d = e.fabrics, e.d
            contact(f.items["pillow1"])
            j = d.joint("free_pillow1")
            j.qpos[:3] = [-2.49, -0.47, 0.795]
            mj.mj_forward(e.m, d)
            state = f.backed_throw(e.m, d)
            before = d.qfrc_applied.copy()
            pressure = f.support_throw(e.m, d, state)
            diff = d.qfrc_applied - before
            down = diff[f.seat_start : f.seat_start + 60].sum()
            up = sum(diff[e.m.joint(f"free_pillow{k}").dofadr[0] + 2] for k in range(3))
            assert up > 0
            np.testing.assert_allclose([up, down], pressure.sum(), rtol=1e-5)
            d.qfrc_applied[:] = before
            e.step(e.normalize(d.ctrl))
            np.testing.assert_array_equal(d.qfrc_applied, before)
            assert not d.warning.number.any()
            print(robot, "pillow and foam", up, down, flush=True)


def trial(e, record=None, control=False, rigid=False, steps=90):
    from contextlib import ExitStack
    from unittest.mock import patch

    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    d = e.d
    f = e.fabrics
    p = f.items["pillow1"]
    t = f.items["throw"]
    q = d.joint("free_pillow1").qpos
    delta = np.array([-2.49, -0.47, 0.86]) - q[:3]
    q[:3] += delta
    p.p += delta
    p.prev[:] = p.p
    mj.mj_forward(e.m, d)
    action = e.normalize(d.ctrl)
    trace = []
    # Isolate tangential transfer while retaining support under the pillow.
    backed = f.backed_throw

    def stationary(m, d):
        state = backed(m, d)
        if state is not None:
            state.yarn.fill(0)
        return state

    with ExitStack() as stack:
        if rigid:
            stack.enter_context(
                patch.object(f, "press_folds", lambda state, pressure: None)
            )
        for i in range(32 if rigid else steps):
            if i == 32:
                if control:
                    stack.enter_context(
                        patch.object(f, "throw_feedback", lambda m, d, l, s: (l, s))
                    )
                    stack.enter_context(patch.object(f, "backed_throw", stationary))
                t.grab = int(
                    np.argmin(np.linalg.norm(t.p - [-2.28, -0.3, 0.55], axis=1))
                )
                origin = t.p[t.grab].copy()
            if 32 <= i < 60:
                t.target[:] = origin + np.array([0.11, 0.18, 0.09]) * min(
                    (i - 32) / 25, 1
                )
            if i == 60:
                t.grab = -1
            e.step(action)
            rows, _, rx = t.reactions
            hit = rx[f.body[rows] == p.body, :3]
            # Test clearance of both physical filling and fabric against
            # the loaded seat, independent of the pillow's crown height.
            seat = d.qpos[e.upholstery.positions[:60]]
            low = min(p.filling_bottom(d), p.p[:, 2].min())
            assert low >= 0.55 - seat.max() - 0.003, (i, low, seat.max())
            assert not crossings(p), i
            n = crossings(t)
            trace.append([*q[:3], *hit.sum(0), t.p[:, 2].max(), n])
            if i % 10 == 9 or n:
                print(i, q[:3].round(4), hit.sum(0).round(3), n, flush=True)
            if record and i % 2 == 0:
                record(i)
    assert not d.warning.number.any()
    a = np.asarray(trace)
    print("peak crossings", a[:, -1].max(), "final", a[-1, -1], flush=True)
    assert np.isfinite(a).all()
    if not control:
        assert not a[:, -1].any()
    return a


def movie(e):
    Path("outputs/lounge").mkdir(exist_ok=True, parents=True)
    _, ctx = window(False)
    ff = None
    try:
        r = Renderer(ctx, e, (1280, 800))
        out = ctx.simple_framebuffer(r.size)
        c = Camera()
        c.eye = np.array([-1.32, -0.87, 1.23])
        c.target = np.array([-2.52, -0.42, 0.675])
        c.mm = 33
        ff = encoder(out, "Throw-contact")

        def record(i):
            r.draw(c, out)
            if i in (0, 28, 58, 88):
                snapshot(out, Path(f"outputs/lounge/contact-{i}.png"))
            ff.stdin.write(out.read())
            assert ctx.error == "GL_NO_ERROR"

        return trial(e, record)
    finally:
        if ff:
            ff.stdin.close()
            assert ff.wait() == 0
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    if "--compare" in sys.argv:
        root = Path("outputs/lounge")
        pull, control = [np.load(root / f"{name}.npy") for name in ("pull", "control")]
        np.testing.assert_allclose(pull[:32], control[:32], atol=1e-7)
        delta = pull[59, :2] - control[59, :2]
        assert delta @ np.array([0.11, 0.18]) > 0
        assert np.linalg.norm(delta) > 0.005
        print("Horizontal difference at release (mm)", 1000 * np.linalg.norm(delta))
        sys.exit(0)
    if "--balance" in sys.argv:
        balance()
        sys.exit(0)
    with Apartment(look_at_table=True) as e:
        if "--compression" in sys.argv:
            old = trial(e, rigid=True)
            new = np.load(Path("outputs/lounge/pull.npy"))[:32]
            np.testing.assert_allclose(new[:2], old[:2])
            # Mean of the final 200 ms before starting the pull.
            drop = (old[-10:, [2, 6]] - new[-10:, [2, 6]]).mean(0)
            print("Pillow centre and highest fold drop (mm)", drop * 1000)
            assert (drop > 0.005).all()
            sys.exit(0)
        if "--control" in sys.argv:
            a = trial(e, control=True)
        else:
            a = movie(e) if "--movie" in sys.argv else trial(e)
        root = Path("outputs/lounge")
        root.mkdir(exist_ok=True, parents=True)
        np.save(root / ("control.npy" if "--control" in sys.argv else "pull.npy"), a)
