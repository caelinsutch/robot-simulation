"""Film the off-center grasp through release on each arm, aligned at closure."""

import argparse

import glfw
import numpy as np

from arms import MODELS
from grip_demo import encoder
from realtime import Apartment, Playback, Renderer, snapshot, window


def film(e):
    robot = e.robot
    play = Playback(e)
    _w, ctx = window(False)
    r = Renderer(ctx, e, (800, 1000))
    out = ctx.simple_framebuffer(r.size)
    ff = encoder(r, "Close-" + robot)
    start = 312 if robot == "taku" else 195
    end = {"taku": 567, "so101": 530, "piper": 490}[robot]
    cam = play.camera
    fixed = e.d.joint("free_pillow3").qpos[:3].copy()
    direction = cam.eye - cam.target
    direction = direction / np.linalg.norm(direction)
    try:
        for tick in range(end):
            play.step()
            if tick < start - 74 or (tick - start) % 2:
                continue
            center = e.d.xpos[e.m.body("pillow3").id]
            cam.target = 0.72 * center + 0.28 * fixed + np.array([0, 0, 0.036])
            cam.eye = cam.target + direction * 0.54
            cam.mm = 36
            r.draw(cam, out)
            ff.stdin.write(out.read())
            if tick - start == 96:
                snapshot(out, "outputs/Close-" + robot + ".png")
            assert ctx.error == "GL_NO_ERROR"
        assert (
            play.info["success"]
            and not e.fabrics.pinch.slip
            and e.fabrics.pinch.piece is None
        )
    finally:
        ff.stdin.close()
        assert ff.wait() == 0
        glfw.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", choices=MODELS, required=True)
    args = parser.parse_args()
    with Apartment(
        robot=args.robot, look_at_table=True, bench_pillow=True, flat=True
    ) as env:
        film(env)
