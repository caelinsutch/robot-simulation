"""Synchronize the three approaches at jaw closure and film both views per arm."""

import argparse
import subprocess
from pathlib import Path

import glfw
import numpy as np

from arms import LABELS, MODELS
from grip_demo import encoder
from realtime import Apartment, Camera, Playback, Renderer, snapshot, window


def film(env):
    play = Playback(env)
    _w, ctx = window(False)
    r = Renderer(ctx, env, (1280, 960))
    out = ctx.simple_framebuffer((640, 480))
    robot = env.robot
    eye = Camera()
    wrist = Camera()
    wrist.sensor = "wrist"
    if robot == "taku":
        eye.eye = np.array([1.68, -0.87, 1.28])
        eye.target = np.array([0.52, -0.10, 1.075])
        eye.mm = 24
    else:
        eye.eye = np.array([0.52, -0.91, 1.11])
        eye.target = np.array([0.98 if robot == "so101" else 0.925, -0.25, 0.93])
        eye.mm = 30
    # read() returns the rows bottom first, so the wrist goes in first.
    side = ctx.simple_framebuffer((640, 960))
    prefix = robot + ("-flat" if env.bench_pillow else "")
    ff = encoder(side, prefix + "-views")
    start = 211 if robot == "taku" else 94
    end = 567 if robot == "taku" else 420
    if env.bench_pillow:
        eye = play.camera
        eye.mm *= 0.86
        end = {"so101": 530, "piper": 490, "taku": 567}[robot]
    seen = False
    try:
        for tick in range(end):
            play.step()
            seen |= bool(play.info.get("grasp" if env.bench_pillow else "lift"))
            dt = tick - start
            if dt < 0 or (not env.bench_pillow and dt >= 326) or dt % 2:
                continue
            r.draw(eye, out)
            wide = out.read()
            r.draw(wrist, out, reuse_shadows=True)
            ff.stdin.write(out.read() + wide)
            if dt == 156:
                snapshot(out, f"outputs/{prefix}-close-wrist.png")
            assert ctx.error == "GL_NO_ERROR"
        print(robot, play.info, flush=True)
        assert seen and play.info["success"] and not play.info["slip"]
        assert not env.d.warning.number.any()
    finally:
        ff.stdin.close()
        assert ff.wait() == 0
        glfw.terminate()


def join(flat=False):
    suffix = "-flat" if flat else ""
    args = ["ffmpeg", "-y", "-v", "error"]
    for robot in MODELS:
        args += ["-i", f"outputs/{robot}{suffix}-views.mp4"]
    filters = [
        "hstack=inputs=3",
        "drawbox=x=0:y=438:w=iw:h=42:color=black@.54:t=fill",
    ]
    font = Path("/System/Library/Fonts/Supplemental/Arial.ttf")
    for i, robot in enumerate(MODELS):
        filters.append(
            f"drawtext=fontfile={font}:text='{LABELS[robot]}':fontcolor=white:fontsize=22:x={i * 640 + 16}:y=447"
        )
    subprocess.run(
        [
            *args,
            "-filter_complex",
            ",".join(filters),
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-movflags",
            "+faststart",
            "outputs/Pillow-Cameras.mp4" if flat else "outputs/Robot-Cameras.mp4",
        ],
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", choices=MODELS)
    parser.add_argument("--flat", action="store_true")
    args = parser.parse_args()
    for robot in [args.robot] if args.robot else MODELS:
        with Apartment(
            look_at_table=True, robot=robot, bench_pillow=args.flat, flat=args.flat
        ) as e:
            film(e)
    if not args.robot:
        join(args.flat)
