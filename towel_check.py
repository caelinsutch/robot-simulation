"""Compare the draped hem and counter contact across kitchen layouts."""

from pathlib import Path

import glfw
import numpy as np

from realtime import Apartment, Playback, Renderer, snapshot, window


def views(e):
    path = Path("outputs/linen")
    path.mkdir(parents=True, exist_ok=True)
    p = Playback(e, "busy", 18)
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1600, 1000))
        out = ctx.simple_framebuffer(r.size)
        for level, seed in [("busy", 18), ("slight", 7), ("busy", 37)]:
            p.mess, p.layout = level, seed
            p.reset()
            t = e.fabrics.items["towel"]
            for k in range(55):
                p.step()
            assert 0.809 < t.p[:, 2].min() < 0.935
            assert 0.944 < t.p[:, 2].max() < 0.99
            y, z = t.p[:, 1:].T
            assert not ((y > 2.219) & (z > 0.879) & (z < 0.941)).any()
            p.on_key(None, ord("Y"), 0, glfw.PRESS, 0)
            r.draw(p.camera, out)
            snapshot(out, path / f"kitchen-{seed}.png")
            c = p.camera
            c.target = np.array([t.p[:, 0].mean(), 2.265, 0.934])
            c.eye = c.target + [-0.26, -0.49, 0.284]
            c.mm = 49
            r.draw(c, out)
            snapshot(out, path / f"hem-{seed}.png")
            assert ctx.error == "GL_NO_ERROR"
    finally:
        ctx.release()
        glfw.terminate()


def drag(e):
    p = Playback(e, "busy", 18)
    t = e.fabrics.items["towel"]
    for _ in range(25):
        p.step()
    center = t.p[len(t.p) // 2]
    dist, node = t.hit(center + [0.0003, 0.0001, 0.25], np.array([0.0, 0.0, -1.0]))
    assert 0.24 < dist < 0.26 and node >= 0
    start = t.p[node].copy()
    t.grab = node
    for k in range(40):
        t.target[:] = start + [0, 0.07 * (k / 39), 0.25 * (k / 39)]
        p.step()
    lift = t.p[:, 2].min()
    t.grab = -1
    for _ in range(65):
        p.step()
    print("Min z during lift and after release", lift, t.p[:, 2].min(), flush=True)
    assert lift > 1.00 and 0.941 < t.p[:, 2].min() < 0.946
    assert not e.d.warning.number.any() and np.isfinite(t.draw()).all()


def camera():
    import mujoco as mj
    from PIL import Image

    from vision import VisionApartment

    with VisionApartment(sensors=("head",)) as v:
        v.reset(seed=3, options={"mess": "busy", "layout": 18})
        e = v.unwrapped
        for _ in range(24):
            e.step(e.normalize(e.d.ctrl))
        # Turn the physical head within its joint limits for a kitchen inspection.
        e.d.joint("head_yaw_joint").qpos[0] = 1.04
        e.d.joint("head_pitch_joint").qpos[0] = 0.0
        mj.mj_forward(e.m, e.d)
        on = v.observation(None)["head"]
        Image.fromarray(on).save("outputs/linen/head.png")
        e.fabrics.items["towel"].enabled = False
        off = v.observation(None)["head"]
        changed = (np.abs(on.astype(float) - off).max(axis=2) > 8).sum()
        print("Head pixels changed", changed, flush=True)
        assert changed > 50


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--views", action="store_true")
    args = parser.parse_args()
    with Apartment(look_at_table=True) as e:
        drag(e)
        if args.views:
            views(e)
    if args.views:
        camera()
