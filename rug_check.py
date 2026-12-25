"""Fixed rug inspection views and contact checks."""

import argparse
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from realtime import Camera, Renderer, snapshot, window
from run import Apartment


def views(e, label):
    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    a = e.normalize(e.d.ctrl)
    for _ in range(9):
        e.step(a)
    _, ctx = window(False)
    folder = Path("outputs/rug")
    folder.mkdir(parents=True, exist_ok=True)
    try:
        r = Renderer(ctx, e, (1536, 1024))
        out = ctx.simple_framebuffer(r.size)
        for i, (eye, target, mm) in enumerate(
            [
                ((0.29, -2.53, 1.08), (-1.76, -0.41, 0.27), 28),
                ((-0.23, -2.16, 0.26), (-0.81, -1.62, 0.01), 43),
                ((-1.13, -2.036, 0.113), (-1.24, -1.81, 0.009), 45),
                ((-0.61, -0.64, 0.266), (-1.027, -0.425, 0.01), 49),
                ((-1.17, -1.85, 0.24), (-1.64, -1.37, 0.072), 47),
                ((-0.47, -1.92, 0.19), (-0.697, -1.77, 0.009), 43),
            ]
        ):
            cam = Camera()
            cam.eye = np.array(eye)
            cam.target = np.array(target)
            cam.mm = mm
            r.draw(cam, out)
            snapshot(out, folder / f"{label}-{i}.png")
            assert ctx.error == "GL_NO_ERROR"
    finally:
        ctx.release()
        glfw.terminate()


def release(e, height, record=None):
    m, d = e.m, e.d
    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    b = d.joint("free_weight")
    b.qpos[:3] = [-1.14, -0.49, 0.13 + height]
    b.qvel[:] = 0
    mj.mj_forward(m, d)
    pair = {m.geom("weight_surface").id, m.geom("rug_pile").id}
    stride = round(0.005 / m.opt.timestep)
    levels = []
    hit = False
    for i in range(90 * stride):
        mj.mj_step(m, d)
        if record and i % stride == 0:
            e.rug.advance(d, stride * m.opt.timestep)
        hit |= any(set(c.geom) == pair for c in d.contact)
        levels.append(b.qpos[2] - 0.12)
        if record and i % stride == 0:
            record(i // stride)
    levels = np.array(levels)
    print(
        height,
        "m release, peak compression, settled compression, rebound (mm)",
        1000
        * np.array(
            [
                0.01 - levels.min(),
                0.01 - levels[-1],
                max(0, levels[levels.argmin() :].max() - 0.01),
            ]
        ),
        flush=True,
    )
    assert hit and levels.min() > 0.002 and 0.008 < levels[-1] < 0.0099
    assert np.ptp(levels[-60:]) < 0.0001 and not d.warning.number.any()
    assert 0.007 < d.body("basket").xpos[2] - 0.116 < 0.0101
    return 0.01 - levels.min()


def check(e):
    from rug import contact_map, woven

    v, f = woven()
    assert (v[:, 2] > 0).all() and np.isfinite(v).all()
    assert 0 <= f.min() and f.max() < len(v)
    assert np.allclose(np.linalg.norm(v[:, 3:6], axis=1), 1.0)
    assert contact_map().max() > 120
    assert np.all(np.diff([release(e, h) for h in (0.0, 0.05, 0.15, 0.30)]) > 0)


def movie(e):
    from grip_demo import encoder

    e.reset(seed=3)
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1440, 900))
        out = ctx.simple_framebuffer(r.size)
        cam = Camera()
        cam.target = np.array([-1.14, -0.49, 0.192])
        ff = encoder(out, "Rug-drop")

        def record(i):
            cam.eye = np.array([-0.405, -0.94 + 0.002 * i, 0.202])
            cam.mm = 33
            r.draw(cam, out)
            ff.stdin.write(out.read())
            if i in (10, 35, 72):
                snapshot(out, Path(f"outputs/rug/ball-{i}.png"))
            assert ctx.error == "GL_NO_ERROR"

        try:
            release(e, 0.15, record)
        finally:
            ff.stdin.close()
            assert ff.wait() == 0
    finally:
        ctx.release()
        glfw.terminate()


def tracks(e):
    from grip_demo import encoder

    _, ctx = window(False)
    ff = None
    try:
        e.reset(seed=3, options={"mess": "busy", "layout": 18})
        m, d = e.m, e.d
        ball = d.joint("free_weight")
        ball.qpos[:] = [-1.13, -0.89, 0.131, 1, 0, 0, 0]
        ball.qvel[:] = [0, 0.68, 0, -4.0, 0, 0]
        mj.mj_forward(m, d)
        assert not e.rug.field.any()
        cam = Camera()
        cam.eye = np.array([-0.29, -0.94, 0.56])
        cam.target = np.array([-1.13, -0.405, 0.065])
        cam.mm = 31
        r = Renderer(ctx, e, (1440, 960))
        out = ctx.simple_framebuffer(r.size)
        ff = encoder(out, "Rug-tracks")
        hold = e.normalize(d.ctrl)
        for i in range(81):
            e.step(hold)
            if i % 2:
                continue
            r.draw(cam, out)
            ff.stdin.write(out.read())
            assert ctx.error == "GL_NO_ERROR"
        assert not d.warning.number.any()

        def save(tag):
            r.draw(cam, out)
            assert ctx.error == "GL_NO_ERROR"
            snapshot(out, Path(f"outputs/rug/track-{tag}.png"))
            return np.frombuffer(out.read(), np.uint8).copy()

        pressed = save("fresh")
        field = e.rug.field
        print(
            "ball position, compression",
            ball.qpos[:3],
            field[:, :, 0].max(),
            flush=True,
        )
        assert ball.qpos[1] > -0.23
        x, y = ((np.array([-1.13, -0.6]) + [2.5, 1.82]) * e.rug.scale).astype(int)
        imprint = field[y, x, 0]
        assert 0.2 < imprint <= 1.0
        # Hold the final pose for comparison. Advance the recovery model
        # using final contact forces only, keeping the load under the ball.
        e.rug.advance(d, 3 * e.rug.recovery)
        np.testing.assert_allclose(field[y, x, 0], imprint * np.exp(-3), rtol=1.0e-5)
        recovered = save("recovered")
        delta = abs(pressed.astype(float) - recovered)
        print("imprint and changed channels", imprint, (delta > 4).sum(), flush=True)
        assert (delta > 4).sum() > 500
        e.reset(seed=3)
        assert not field.any()
    finally:
        ctx.release()
        glfw.terminate()
        if ff:
            ff.stdin.close()
            assert ff.wait() == 0


def camera():
    from PIL import Image

    from vision import VisionApartment

    with VisionApartment() as v:
        v.reset(seed=3, options={"mess": "busy", "layout": 18})
        e = v.unwrapped
        e.d.qpos[:7] = [-0.1, -1.27, 0, 0, 0, 0, 1]
        e.d.joint("head_yaw_joint").qpos[0] = -0.32
        e.d.joint("head_pitch_joint").qpos[0] = 0.51
        mj.mj_forward(e.m, e.d)
        obs = v.observation(None)
        assert v.observation_space.contains(obs) and v.ctx.error == "GL_NO_ERROR"
        Image.fromarray(obs["head"]).save("outputs/rug/head.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", nargs="?", default="after")
    mode = parser.add_mutually_exclusive_group()
    for name in ("movie", "check", "camera", "tracks"):
        mode.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    Path("outputs/rug").mkdir(parents=True, exist_ok=True)
    if args.camera:
        camera()
    else:
        with Apartment(look_at_table=True) as e:
            if args.tracks:
                tracks(e)
            elif args.check:
                check(e)
            elif args.movie:
                movie(e)
            else:
                views(e, args.label)
