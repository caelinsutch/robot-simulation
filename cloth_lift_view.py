"""Replay a measured napkin lift without rerunning the controller for each view."""

import argparse
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from arms import MODELS
from grip_demo import test
from realtime import Apartment, Camera, Playback, Renderer, snapshot, window

OUT = Path("outputs/load/final")
AT = {"taku": 440, "piper": 275, "so101": 275}


class Lift(Playback):
    def __init__(self, e):
        super().__init__(e)
        self.samples = []
        self.frame = 0

    def step(self):
        super().step()
        self.frame += 1
        e = self.env
        t = e.fabrics.items["napkin"]
        grip = e.fabrics.pinch
        if grip.piece is t:
            self.samples.append((self.frame, t.p[:, 2].min(), grip.load, *t.reaction))
            if self.frame == AT[e.robot]:
                np.savez(
                    OUT / f"{e.robot}-{self.frame}.npz",
                    p=t.p,
                    prev=t.prev,
                    q=e.d.qpos,
                    target=t.target,
                )


def capture(e, record):
    robot = e.robot
    if record:
        play = Lift(e)
        test(play)
        np.savetxt(OUT / f"{robot}.csv", play.samples, delimiter=",")
    tick = AT[robot]
    rows = np.loadtxt(OUT / f"{robot}.csv", delimiter=",")
    lifted = rows[:, 1] > 0.748
    assert lifted.any()
    print(robot, "median vertical load (N)", -np.median(rows[lifted, 5]), flush=True)
    e.reset(seed=3, options={"cloth": True})
    cloth = e.fabrics.items["napkin"]
    with np.load(OUT / f"{robot}-{tick}.npz") as state:
        cloth.p[:] = state["p"]
        cloth.prev[:] = state["prev"]
        e.d.qpos[:] = state["q"]
        target = state["target"]
    mj.mj_forward(e.m, e.d)
    assert abs(cloth.p[:, 2].min() - rows[rows[:, 0] == tick, 1].item()) < 1.0e-6
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1320, 880))
        out = ctx.simple_framebuffer(r.size)
        c = Camera()
        sign = 1 if robot == "taku" else -1
        for name, offset, mm, below in [
            ("hold", [sign * 0.215, -0.304, 0.115], 36, 0.073),
            ("detail", [sign * 0.067, -0.139, 0.024], 59, 0.006),
        ]:
            c.target = target - [0, 0, below]
            c.eye = c.target + offset
            c.mm = mm
            r.draw(c, out)
            snapshot(out, OUT / f"{robot}-{name}.png")
            assert ctx.error == "GL_NO_ERROR"
        wrist = ctx.simple_framebuffer((640, 480))
        c.sensor = "wrist"
        r.draw(c, wrist, reuse_shadows=True)
        snapshot(wrist, OUT / f"{robot}-wrist.png")
        assert ctx.error == "GL_NO_ERROR"
    finally:
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("robot", choices=MODELS)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with Apartment(look_at_table=True, robot=args.robot) as env:
        capture(env, args.record)
