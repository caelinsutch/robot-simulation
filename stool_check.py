"""Matched stool placement, mechanical and camera checks."""

import sys
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

import stools
from realtime import Apartment, Camera, Playback, Renderer, snapshot, window
from ware_check import check_faces

OUT = Path("outputs/stools")


def physics(e, draw=None):
    m, d = e.m, e.d
    e.reset(seed=3)
    ids = [m.body(f"stool{i}").id for i in range(2)]
    print(
        e.robot,
        m.nq,
        m.nv,
        sum(m.joint(i).name.startswith("free_") for i in range(m.njnt)),
        flush=True,
    )
    for i in range(2):
        v, f = stools.mesh(i)
        check_faces(v, f)
        np.testing.assert_allclose(v[:, 2].min(), -stools.HEIGHT)
    for i in range(400):
        level = "slight" if i % 2 else "busy"
        q = list(stools.layout(level, i))
        np.testing.assert_array_equal(q, list(stools.layout(level, i)))
        for j, pose in enumerate(q):
            d.joint(f"free_stool{j}").qpos[:] = pose
        mj.mj_forward(m, d)
        for c in d.contact:
            if set(m.geom_bodyid[c.geom]).intersection(ids):
                assert m.geom("apt_floor").id in c.geom and c.dist > -0.0001, (
                    i,
                    c.geom,
                    c.dist,
                )
    print("400 placements clear", flush=True)
    for high in (False, True):
        e.reset(seed=3, options={"mess": "busy", "layout": 18})
        j = d.joint("free_stool1")
        start = j.qpos[:3].copy()
        body = d.body("stool1")
        for k in range(140):
            body.xfrc_applied[:] = 0
            if 12 <= k < 20:
                force = 49 if high else 20
                body.xfrc_applied[0] = force
                if high:
                    body.xfrc_applied[4] = force * (
                        body.xpos[2] - body.xipos[2] + 0.015
                    )
            mj.mj_step(m, d, nstep=e.skip)
            if draw:
                mj.mj_forward(m, d)
                draw(k, high)
            if k == 10:
                feet = [d.geom(f"stool1_foot{i}").xpos[2] for i in range(4)]
                np.testing.assert_allclose(feet, 0.012, atol=0.0004)
        print(
            "seat push" if high else "centre push",
            j.qpos[:3] - start,
            body.xmat[8],
            j.qvel,
            flush=True,
        )
        assert not d.warning.number.any()
        if not high:
            assert j.qpos[0] > start[0] + 0.02 and body.xmat[8] > 0.99
            assert np.linalg.norm(j.qvel) < 0.01
        else:
            assert body.xmat[8] < 0.5


def select(e):
    play = Playback(e, "busy", 18)
    seat = e.d.body("stool1")
    start = seat.xpos.copy()
    play.camera.target = start
    play.camera.eye = start + [0.51, -0.55, 0.32]
    play.camera.mm = 36
    play.select((640, 360), (1280, 720))
    assert play.grab and play.grab[0] == seat.id
    play.cursor = (713, 231)
    for _ in range(23):
        play.step()
    print("pointer lift", seat.xpos - start, flush=True)
    assert seat.xpos[2] > start[2] + 0.03
    play.grab = None
    for _ in range(46):
        play.step()
    print("release", seat.xpos - start, flush=True)
    assert abs(seat.xpos[2] - start[2]) < 0.001 and seat.xmat[8] > 0.99
    assert not e.d.warning.number.any()


def views(e):
    OUT.mkdir(exist_ok=True, parents=True)
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1440, 900))
        out = ctx.simple_framebuffer(r.size)
        play = Playback(e)
        play.on_key(None, glfw.KEY_O, 0, glfw.PRESS, 0)
        c = play.camera
        target0, offset0, mm0 = c.target, c.eye - c.target, c.mm
        for level in ("tidy", "slight", "busy"):
            e.reset(seed=3, options={"mess": level, "layout": 18})
            for _ in range(5):
                e.step(e.normalize(e.d.ctrl))
            seat = e.d.body("stool1").xpos.copy()
            for suffix, target, offset, lens in [
                ("pair", target0, offset0, mm0),
                ("room", [0.96, 0.19, 0.73], [1.95, -2.4, 1.0], 27),
                ("seat", seat, [0.42, -0.32, 0.40], 42),
                ("feet", seat - [0, 0, 0.265], [0.58, -0.34, 0.11], 31),
            ]:
                c.target = np.array(target)
                c.eye = c.target + offset
                c.mm = lens
                r.draw(c, out)
                snapshot(out, OUT / f"{level}-{suffix}.png")
                assert ctx.error == "GL_NO_ERROR"
    finally:
        ctx.release()
        glfw.terminate()


def movie(e):
    from grip_demo import encoder

    OUT.mkdir(exist_ok=True, parents=True)
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1280, 800))
        out = ctx.simple_framebuffer(r.size)
        c = Camera()
        ff = encoder(out, "Stool-motion")

        def draw(k, high):
            if k == 0:
                c.target = e.d.body("stool1").xpos + (
                    [0.48, -0.16, -0.20] if high else [0.035, 0, -0.20]
                )
                c.eye = c.target + (
                    [0.56, -1.75, 0.72] if high else [0.77, -1.06, 0.43]
                )
                c.mm = 27 if high else 34
            r.draw(c, out)
            assert ctx.error == "GL_NO_ERROR"
            ff.stdin.write(out.read())
            if k in (0, 38, 80, 139):
                snapshot(out, OUT / f"{'tip' if high else 'slide'}-{k}.png")

        try:
            physics(e, draw)
        finally:
            ff.stdin.close()
            assert ff.wait() == 0
    finally:
        ctx.release()
        glfw.terminate()


def camera(robot):
    from PIL import Image

    from vision import VisionApartment

    OUT.mkdir(exist_ok=True, parents=True)
    sensor = "head" if robot == "taku" else "bench"
    with VisionApartment(sensors=(sensor,), robot=robot) as v:
        obs, _ = v.reset(seed=3, options={"mess": "busy", "layout": 18})
        assert v.observation_space.contains(obs)
        e = v.unwrapped
        d = e.d
        # A stool pulled out beyond the occluding worktop in the camera sight line.
        d.joint("free_stool0").qpos[:3] = [
            2.32,
            -0.51 if robot == "taku" else 0.43,
            stools.HEIGHT,
        ]
        mj.mj_forward(e.m, d)
        on = v.observation(None)[sensor]
        Image.fromarray(on).save(OUT / f"{robot}.png")
        pixels = (np.abs(on.astype(int) - obs[sensor]).max(axis=2) > 5).sum()
        print(robot, pixels, flush=True)
        assert pixels > 40 and v.ctx.error == "GL_NO_ERROR"


if __name__ == "__main__":
    if "--cameras" in sys.argv:
        for robot in ("taku", "so101", "piper"):
            camera(robot)
    else:
        with Apartment(look_at_table=True) as e:
            if "--views" in sys.argv:
                views(e)
            elif "--movie" in sys.argv:
                movie(e)
            else:
                physics(e)
                select(e)
