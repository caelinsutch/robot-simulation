"""Inspect the landing tray and exercise actual placement and support."""

import argparse
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from realtime import Camera, Renderer, snapshot, window
from run import Apartment


def photos(e, label):
    folder = Path("outputs/tray")
    folder.mkdir(parents=True, exist_ok=True)
    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1600, 1000))
        out = ctx.simple_framebuffer(r.size)
        cam = Camera()
        a = e.normalize(e.d.ctrl)
        for _ in range(12):
            e.step(a)
        for k, (eye, target, mm) in enumerate(
            [
                ((0.326, -0.325, 1.195), (0.72, 0.08, 0.755), 49),
                ((0.43, -0.252, 0.924), (0.601, -0.029, 0.77), 63),
                ((-0.026, -0.355, 1.524), (0.82, -0.045, 0.773), 31),
                ((0.32, 0.145, 1.172), (0.72, 0.08, 0.765), 49),
                ((0.75, 0.19, 0.99), (0.612, -0.018, 0.765), 54),
            ]
        ):
            if k == 3:
                e.d.joint("object_pose").qpos[:3] = e.goal + [0.024, -0.031, 0.05]
                for _ in range(25):
                    e.step(a)
            cam.eye = np.array(eye)
            cam.target = np.array(target)
            cam.mm = mm
            r.draw(cam, out)
            snapshot(out, folder / f"{label}-{k}.png")
            assert ctx.error == "GL_NO_ERROR"
    finally:
        ctx.release()
        glfw.terminate()


def check(e):
    from lived_in import arrange

    m, d = e.m, e.d
    print(m.nq, m.nv, m.body_mass[e.tray_body])
    for i in range(400):
        mj.mj_resetDataKeyframe(m, d, m.key("home").id)
        arrange(e, "slight" if i % 2 else "busy", i)
        mj.mj_forward(m, d)
        for c in d.contact:
            if e.tray_body in m.geom_bodyid[c.geom]:
                assert c.dist >= -0.0001, (i, c.geom, c.dist)
    print("400 layouts clear")
    from appliance_check import check_selection
    from realtime import Playback

    play = Playback(e, "busy", 18)
    play.camera.eye = np.array([0.326, -0.325, 1.195])
    play.camera.target = e.goal.copy()
    play.camera.mm = 49
    check_selection(play, e.goal - [0, 0, 0.025], "tray")


def slide(e):
    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    m, d = e.m, e.d
    b = d.body("tray")
    d.joint("object_pose").qpos[:3] = e.goal + [-0.068, 0, 0.060]
    mj.mj_forward(m, d)
    start = b.xpos.copy()
    a = e.normalize(d.ctrl)
    hit = False
    for k in range(85):
        b.xfrc_applied[0] = 29 if 20 <= k < 23 else 0
        _, reward, _, _, info = e.step(a)
        assert reward == 0 and not info["success"]
        local = b.xmat.reshape(3, 3).T
        np.testing.assert_allclose(local @ (e.goal - b.xpos), [0, 0, 0.035], atol=1e-7)
        assert np.max(np.abs((local @ (d.geom_xpos[e.block] - b.xpos))[:2])) < 0.104
        if k == 19:
            assert e.task.held > 0
        if k == 20:
            assert e.task.held == 0
        hit |= any(
            e.block in c.geom and m.geom("tray_rail2").id in c.geom for c in d.contact
        )
        yield k
    print("travel", b.xpos - start, "rim", hit, "placement", info["placement"])
    assert hit and b.xpos[0] - start[0] > 0.1 and info["placement"]


def movie(e):
    from grip_demo import encoder

    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1440, 900))
        out = ctx.simple_framebuffer(r.size)
        ff = encoder(out, "Tray-slide")
        cam = Camera()
        try:
            for k in slide(e):
                cam.eye = np.array([0.38 + 0.09 * k / 84, -0.31, 1.28])
                cam.target = np.array([0.79, 0.08, 0.80])
                cam.mm = 42
                r.draw(cam, out)
                ff.stdin.write(out.read())
                assert ctx.error == "GL_NO_ERROR"
        finally:
            ff.stdin.close()
            assert ff.wait() == 0
    finally:
        ctx.release()
        glfw.terminate()


def cameras():
    from PIL import Image

    from arms import MODELS
    from vision import VisionApartment

    folder = Path("outputs/tray")
    folder.mkdir(parents=True, exist_ok=True)
    for robot in MODELS:
        with VisionApartment(robot=robot) as v:
            obs, _ = v.reset(seed=3, options={"mess": "busy", "layout": 18})
            assert v.observation_space.contains(obs)
            assert v.ctx.error == "GL_NO_ERROR"
            for key in v.sensors:
                Image.fromarray(obs[key]).save(folder / f"{robot}-{key}.png")
            print(robot, v.sensors, "reset RGB verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", nargs="?", default="after")
    mode = parser.add_mutually_exclusive_group()
    for key in ("movie", "check", "cameras"):
        mode.add_argument("--" + key, action="store_true")
    args = parser.parse_args()
    if args.cameras:
        cameras()
    else:
        with Apartment(look_at_table=True) as e:
            if args.check:
                check(e)
                for _ in slide(e):
                    pass
            elif args.movie:
                movie(e)
            else:
                photos(e, args.label)
