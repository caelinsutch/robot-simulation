"""Lift from an angled camera, carry clear and drop on the worktop."""

import sys
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from cupboard import CAP_HALF, CLEARANCE, TINS
from realtime import Apartment, Playback, Renderer, lens, snapshot, window

folder = Path("outputs/cupboard")


def test(e, render, movie=False):
    ff = None
    play = Playback(e, "busy", 7, household=True)
    play.on_key(None, glfw.KEY_A, 0, glfw.PRESS, 0)
    m, d = e.m, e.d
    name = "tin5"
    cap = "cap5"
    start = d.body(name).xpos.copy()
    rest = start.copy()
    rest[2] += TINS[5][5] * 0.5 - CAP_HALF + CLEARANCE
    assert start[2] < 1.02
    if render:
        _, ctx = window(False)
        r = Renderer(ctx, e, (1440, 960))
        out = ctx.simple_framebuffer(r.size)

        if movie:
            from grip_demo import encoder

            ff = encoder(out, "Tea-tin")

    def advance(count):
        for _ in range(count):
            play.step()
            if ff:
                r.draw(play.camera, out)
                ff.stdin.write(out.read())

    def shot(label):
        if render:
            r.draw(play.camera, out)
            snapshot(out, folder / f"{label}.png")
            assert ctx.error == "GL_NO_ERROR"

    try:
        folder.mkdir(parents=True, exist_ok=True)
        shot("open")
        cam = play.camera
        if render:
            orig = cam.eye, cam.target, cam.mm
            cam.eye = np.array([-0.556, 2.178, 1.256])
            cam.target = start + [0, 0, 0.043]
            cam.mm = 56
            shot("seal")
            cam.eye, cam.target, cam.mm = orig
        # Start with the counter tin covered. All movement below uses
        # the normal playback force controller and MuJoCo contacts.
        d.joint("free_" + cap).qpos[:3] = rest
        mj.mj_forward(m, d)
        vp, _ = lens(cam.eye, cam.target, 10.125 / cam.mm, 16 / 9)
        pos = vp @ np.r_[rest, 1.0]
        cursor = np.array([800.0, 450.0]) + pos[:2] / pos[3] * [800, -450]
        play.squeeze = True
        play.select(cursor, (1600, 900))
        assert play.grab and play.grab[0] == m.body(cap).id, play.grab
        shot("covered")
        play.cursor = cursor - [0, 62]
        advance(24)
        lift = d.body(cap).xpos[2] - rest[2]
        assert 0.045 < lift < 0.07, lift
        assert np.linalg.norm(d.body(name).xpos - start) < 0.001
        shot("raised")
        play.cursor = cursor + [0.155 / np.linalg.norm(play.grab[3][:, 0]), -62]
        advance(27)
        shot("across")
        play.grab = None
        advance(45)
        print(
            "lift",
            lift,
            "rest",
            d.body(cap).xpos,
            "tin displacement",
            np.linalg.norm(d.body(name).xpos - start),
            flush=True,
        )
        assert abs(d.body(cap).xpos[2] - 0.94 - CAP_HALF) < 0.0005
        assert d.body(cap).xpos[0] - start[0] > 0.125
        assert np.linalg.norm(d.body(name).xpos - start) < 0.001
        assert not d.warning.number.any()
        shot("landed")
    finally:
        if ff:
            ff.stdin.close()
            assert ff.wait() == 0
        if render:
            ctx.release()
            glfw.terminate()


def reseat(e):
    """Drop each lid with small lateral error and a different yaw."""
    e.reset(seed=3, options={"mess": "tidy"})
    m, d = e.m, e.d
    print("Model", m.nq, m.nv, flush=True)
    for i in range(len(TINS)):
        pose = d.joint(f"free_cap{i}").qpos
        pose[:3] += [0.0008 * np.cos(i), 0.0008 * np.sin(i), 0.026]
        pose[3:] = [np.cos(i * 0.61), 0, 0, np.sin(i * 0.61)]
    mj.mj_forward(m, d)
    initial = np.array([d.body(f"tin{i}").xpos.copy() for i in range(len(TINS))])
    for _ in range(40):
        mj.mj_step(m, d, nstep=e.skip)
    mj.mj_forward(m, d)
    assert not d.warning.number.any()
    for i, tin in enumerate(TINS):
        cap = d.body(f"cap{i}")
        body = d.body(f"tin{i}")
        delta = cap.xpos - body.xpos
        err = delta[2] - (tin[5] * 0.5 - CAP_HALF)
        print(
            i,
            "height error mm",
            round(err * 1000, 3),
            "centring mm",
            round(np.linalg.norm(delta[:2]) * 1000, 3),
        )
        assert abs(err) < 0.0004 and np.linalg.norm(delta[:2]) < 0.0027
        assert cap.xmat[-1] > 0.999 and np.linalg.norm(body.xpos - initial[i]) < 0.001
        assert np.linalg.norm(d.joint(f"free_cap{i}").qvel[:3]) < 0.002


if __name__ == "__main__":
    with Apartment(look_at_table=True) as env:
        movie = "--movie" in sys.argv
        if "--reseat" in sys.argv:
            reseat(env)
        else:
            test(env, "--render" in sys.argv or movie, movie)
