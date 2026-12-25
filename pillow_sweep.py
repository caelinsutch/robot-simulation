"""Measure scripted transfer sensitivity to unannounced placement changes."""

import argparse

import mujoco as mj
import numpy as np

from arms import MODELS
from realtime import PILLOW_TICKS, SETTLE_TICKS, Apartment, Playback


def trial(play, dx, dy, yaw):
    play.reset(cloth=True)
    env = play.env
    p = env.fabrics.items["pillow3"]
    pose = env.d.joint("free_pillow3").qpos
    pose[:2] += np.array([dx, dy]) * 0.001
    a = np.deg2rad(yaw)
    pose[3:] = [np.cos(a / 2), 0, 0, np.sin(a / 2)]
    mj.mj_forward(env.m, env.d)
    p.p[:] = p.rest @ env.d.xmat[p.body].reshape(3, 3).T + pose[:3]
    p.prev[:] = p.p
    env.task.start = p.p.mean(0)
    grip = env.fabrics.pinch
    close = 312 if env.robot == "taku" else 195
    residual = []
    for tick in range(PILLOW_TICKS[env.robot]):
        play.step()
        if grip.piece is p:
            point = (
                p.p[p.grab]
                if getattr(p, "patch", None) is None
                else p.patch[1] @ p.p[p.patch[0]]
            )
            residual.append(np.linalg.norm(point - p.target))
        elif tick > close + 50 and not residual:
            break
    at_retraction = bool(play.info["success"])
    if residual:
        for _ in range(SETTLE_TICKS):
            play.step()
        assert env.task.steps == PILLOW_TICKS[env.robot] + SETTLE_TICKS
    assert not env.d.warning.number.any() and np.isfinite(p.p).all()
    print(
        env.robot,
        dx,
        dy,
        yaw,
        "pass"
        if play.info["success"]
        else "slip"
        if grip.slip
        else "miss"
        if not residual
        else "incomplete",
        round(1000 * play.info["peak"], 2),
        len(residual),
        round(play.info["travel"] * 1000, 2),
        env.task.held,
        round(1000 * max(residual, default=0), 3),
        int(at_retraction),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", choices=MODELS, required=True)
    args = parser.parse_args()
    with Apartment(
        look_at_table=True, robot=args.robot, bench_pillow=True, flat=True
    ) as env:
        play = Playback(env)
        for case in [
            (0, 0, 0),
            (5, 0, 0),
            (-5, 0, 0),
            (0, 5, 0),
            (0, -5, 0),
            (0, 0, 12),
            (0, 0, -12),
            (12, -8, 20),
            (-12, 8, -20),
        ]:
            trial(play, *case)
