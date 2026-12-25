"""Repeatable tabletop and in-hand inspection of the live wooden block."""

import argparse
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from arms import MODELS
from hardwood import rounded_block
from realtime import Camera, Playback, Renderer, snapshot, window
from run import Apartment


def views(e, label):
    folder = Path("outputs/block")
    folder.mkdir(parents=True, exist_ok=True)
    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    a = e.normalize(e.d.ctrl)
    for _ in range(10):
        e.step(a)
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1440, 960))
        out = ctx.simple_framebuffer(r.size)
        cam = Camera()
        cam.target = e.d.geom_xpos[e.block].copy()
        for i, (eye, mm) in enumerate(
            [
                ((-0.119, -0.071, 0.083), 36),
                ((0.041, -0.082, 0.058), 33),
                ((-0.39, 0.155, 0.275), 39),
            ]
        ):
            cam.eye = cam.target + eye
            cam.mm = mm
            r.draw(cam, out)
            snapshot(out, folder / f"{label}-{i}.png")
            assert ctx.error == "GL_NO_ERROR"
    finally:
        ctx.release()
        glfw.terminate()


def verify(e):
    m = e.m
    g = m.geom("block")
    mesh = m.mesh(int(g.dataid[0]))
    start = int(mesh.vertadr[0])
    local = m.mesh_vert[start : start + int(mesh.vertnum[0])]
    rot = np.empty(9)
    mj.mju_quat2Mat(rot, g.quat)
    body = local @ rot.reshape(3, 3).T + g.pos
    expected = rounded_block()[0][:, :3]
    directions = np.random.default_rng(3).normal(size=(2048, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    directions = np.vstack((directions, np.eye(3), -np.eye(3)))
    gap = np.max(abs((body @ directions.T).max(0) - (expected @ directions.T).max(0)))
    print(e.robot, "support discrepancy in microns", gap * 1e6, flush=True)
    assert gap < 1e-6
    assert abs(m.body("cube").mass[0] - 0.065) < 1e-8


def lift(e):
    folder = Path("outputs/block")
    folder.mkdir(parents=True, exist_ok=True)
    play = Playback(e, "busy", 18)
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1280, 960))
        out = ctx.simple_framebuffer((640, 480))
        wrist = Camera()
        wrist.sensor = "wrist"
        taken = False
        for k in range(650):
            play.step()
            if play.info.get("lift") and not taken:
                r.draw(wrist, out)
                snapshot(out, folder / f"{e.robot}-wrist.png")
                assert ctx.error == "GL_NO_ERROR"
                taken = True
            if play.finished:
                break
        print(e.robot, k, play.info, flush=True)
        assert taken and play.info["success"] and not play.info["slip"]
        assert not play.info["collisions"] and not e.d.warning.number.any()
    finally:
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lift", choices=MODELS)
    args = parser.parse_args()
    with Apartment(robot=args.lift or "taku", look_at_table=True) as e:
        verify(e)
        if args.lift:
            lift(e)
        else:
            views(e, "after")
