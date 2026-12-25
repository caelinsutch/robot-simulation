"""Film and verify a two-arm sofa transfer with unmodified actuator limits."""

import argparse
import csv
from pathlib import Path

import glfw
import numpy as np

from folds import crossings
from grip_demo import encoder
from realtime import Apartment, Camera, Playback, Renderer, snapshot, window


def trial(e, r=None, one=False, vision=None):
    views = []
    play = Playback(e)
    play.on_key(None, glfw.KEY_J, 0, glfw.PRESS, 0)
    p = e.task.piece
    history = []
    hits = []
    if r:
        out = r.ctx.simple_framebuffer(r.size)
        ff = encoder(r, "Taku-Sofa")
        close = Camera()
        close.eye = np.array([-1.97, -1.42, 1.34])
        close.target = np.array([-2.50, 0.32, 0.81])
        close.mm = 39
    try:
        if one:
            # Negative control. Leave the left arm at the staging pose.
            source = play.controls
            parked = e.d.ctrl[15:22].copy()

            def single():
                for stage, ctrl in source:
                    ctrl[15:22] = parked
                    yield stage, ctrl

            play.controls = single()
        while not play.finished:
            play.step()
            if play.finished:
                break
            tick = len(history)
            info = play.info
            history.append(dict(tick=tick, **info))
            assert not info["assisted"] and not e.d.warning.number.any()
            count = crossings(p)
            if count:
                hits.append((tick, count))
            if vision and tick in (40, 288, 550):
                obs = vision.observation(None)
                assert vision.observation_space.contains(obs)
                assert vision.ctx.error == "GL_NO_ERROR"
                views.append(np.hstack([obs[name] for name in vision.sensors]))
            if r and tick % 2 == 0:
                camera = play.camera if tick < 136 or tick >= 472 else close
                r.draw(camera, out)
                ff.stdin.write(out.read())
                if tick in (80, 288, 550):
                    snapshot(out, f"outputs/Taku-Sofa-{tick}.png")
                assert r.ctx.error == "GL_NO_ERROR"
    finally:
        if r:
            ff.stdin.close()
            assert ff.wait() == 0
    print(history[-1], "crossings", hits[:10], flush=True)
    assert len(history) == 580
    assert not hits, hits[:5]
    if one:
        # Test clearance independently. A parked arm trivially fails the
        # bilateral force criterion even if the other arm lifts the pillow.
        peak = max(row["clearance"] for row in history)
        print("Single-arm peak clearance (m)", peak, flush=True)
        assert peak < 0.025
        assert not info["success"] and info["air_ticks"] == 0
        return
    hold = history[270:305]
    assert all(item["suspended"] for item in hold)
    loads = np.array([[item["right_z"], item["left_z"]] for item in hold])
    print("Mean support by arm (N)", loads.mean(0), flush=True)
    assert (loads.mean(0) > 1).all()
    assert abs(loads.sum(1).mean() - p.mass * 9.81) < 0.2
    assert info["success"] and info["released"] and info["air_ticks"] >= 100
    assert max(row["neighbor_force"] for row in history) == 0
    if not vision:
        with open("outputs/Taku-Sofa.csv", "w") as f:
            writer = csv.DictWriter(f, fieldnames=history[0])
            writer.writeheader()
            writer.writerows(history)
    if vision:
        from PIL import Image

        Image.fromarray(np.vstack(views)).save("outputs/Taku-Views.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--views", action="store_true")
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--single", action="store_true")
    args = parser.parse_args()
    Path("outputs").mkdir(exist_ok=True)
    if args.views:
        from vision import VisionApartment

        with VisionApartment(sensors=("head", "wrist", "wrist_left")) as vision:
            trial(vision.unwrapped, vision=vision)
        raise SystemExit
    with Apartment(look_at_table=True) as env:
        if args.single:
            trial(env, one=True)
        elif args.check:
            trial(env)
            trial(env, one=True)
        else:
            w, ctx = window(False)
            try:
                trial(env, Renderer(ctx, env, (1920, 1080)))
            finally:
                glfw.terminate()
