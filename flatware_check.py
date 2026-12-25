"""Verify resting contacts, replay and picking at the two place settings."""

from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from realtime import Apartment, Playback, Renderer, snapshot, window


def check(e, r, out):
    m, d = e.m, e.d
    p = Playback(e)
    p.pads = {}
    b = d.body("teaspoon")
    print("state", m.nq, m.nv, flush=True)
    for level, seed, plate in [
        ("busy", 18, "plate3"),
        ("busy", 7, None),
        ("slight", 18, None),
        ("tidy", 0, "plate4"),
    ]:
        e.reset(seed=3, options={"mess": level, "layout": seed})
        start = b.xpos.copy()
        mj.mj_step(m, d, nstep=420)
        hits = [
            tuple(m.body(i).name for i in m.geom_bodyid[c.geom])
            for c in d.contact
            if b.id in m.geom_bodyid[c.geom]
        ]
        print(level, seed, start, b.xpos, b.xmat[8], set(hits), flush=True)
        assert hits and not d.warning.number.any() and b.xmat[8] > 0.97
        if plate:
            assert any(plate in pair for pair in hits)
        else:
            assert abs(b.xpos[2] - 0.740) < 0.001
        if level != "busy":
            continue
        cam = p.camera
        cam.target = b.xpos + ([0, 0, 0.006] if plate else [-0.044, 0, 0.02])
        cam.eye = cam.target + (
            [-0.08, -0.324, 0.242] if plate else [0.103, -0.301, 0.303]
        )
        cam.mm = 45 if plate else 37
        r.draw(cam, out)
        assert r.ctx.error == "GL_NO_ERROR"
        snapshot(out, Path(f"outputs/flatware/{seed}.png"))
        cam.target = b.xpos + b.xmat.reshape(3, 3) @ np.array([0.039, 0, 0.004])
        p.select((640, 360), (1280, 720))
        assert p.grab and p.grab[0] == b.id
        p.cursor = (640, 55)
        for _ in range(18):
            p.step()
        print("lift", b.xpos[2] - start[2], flush=True)
        assert b.xpos[2] - start[2] > 0.035
        p.grab = None
        for _ in range(28):
            p.step()
        assert abs(b.xpos[2] - start[2]) < 0.02 and not d.warning.number.any()


def setting(e, r, out):
    p = Playback(e, "busy", 7)
    p.reset(cloth=True)
    for _ in range(22):
        p.step()
    cam = p.camera
    cam.eye = np.array([0.352, -0.917, 1.24])
    cam.target = np.array([0.741, -0.467, 0.761])
    cam.mm = 43
    assert e.fabrics.items["napkin"].enabled
    for name, day in [("breakfast", True), ("evening", False)]:
        cam.daylight = day
        r.draw(cam, out)
        assert r.ctx.error == "GL_NO_ERROR"
        snapshot(out, Path(f"outputs/flatware/{name}.png"))


def cameras():
    from PIL import Image

    from arms import MODELS
    from vision import VisionApartment

    for robot in MODELS:
        with VisionApartment(robot=robot) as env:
            obs, _ = env.reset(seed=3, options={"mess": "busy", "layout": 7})
            assert env.observation_space.contains(obs)
            e = env.unwrapped
            q = e.d.joint("free_teaspoon").qpos
            initial = q.copy()
            q[2] = -2
            mj.mj_forward(e.m, e.d)
            hidden = env.observation(None)
            q[:] = initial
            mj.mj_forward(e.m, e.d)
            replay = env.observation(None)
            name = env.sensors[0]
            np.testing.assert_array_equal(obs[name], replay[name])
            px = np.max(abs(obs[name].astype(float) - hidden[name]), axis=2) > 5
            print(robot, name, px.sum(), flush=True)
            Image.fromarray(obs[name]).save(f"outputs/flatware/{robot}.png")
            assert px.sum() > 10


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--cameras", action="store_true")
    args = parser.parse_args()
    Path("outputs/flatware").mkdir(parents=True, exist_ok=True)
    _, ctx = window(False)
    try:
        with Apartment(look_at_table=True) as e:
            r = Renderer(ctx, e, (1440, 960))
            out = ctx.simple_framebuffer(r.size)
            setting(e, r, out)
            check(e, r, out)
    finally:
        ctx.release()
        glfw.terminate()
    if args.cameras:
        cameras()
