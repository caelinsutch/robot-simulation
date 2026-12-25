"""Validate a cover pinch against the motion of the physical filling."""

import argparse

import glfw
import numpy as np

from arms import MODELS
from folds import crossings
from grip_demo import encoder
from realtime import Apartment, Playback, Renderer, snapshot, window


def test(play, r=None, case="lift"):
    play.reset(cloth=True)
    e = play.env
    p = e.fabrics.items["pillow3"]
    grip = e.fabrics.pinch
    if case == "miss":
        offset = np.array([0, -0.112, 0])
        e.d.joint("free_pillow3").qpos[:3] += offset
        p.p += offset
        p.prev[:] = p.p
    end = {"so101": 530, "piper": 490, "taku": 567}[e.robot]
    close = 312 if e.robot == "taku" else 195
    prefix = e.robot + ("-flat" if e.flat else "")
    if r:
        out = r.ctx.simple_framebuffer(r.size)
        wrist = r.ctx.simple_framebuffer((640, 480))
        ff = encoder(r, prefix + "-Pillow")
    tilt = []
    samples = []
    heights = []
    hits = []
    pull_start = None
    start = e.d.joint("free_pillow3").qpos[:3].copy()
    try:
        for tick in range(end):
            if case == "pull":
                if pull_start is None and heights and heights[-1][1] > 0.035:
                    assert grip.piece is p and not grip.slip
                    pull_start = tick
                if pull_start is not None:
                    e.d.xfrc_applied[p.cells[0], 2] = -6 if tick - pull_start < 6 else 0
            play.step()
            if case == "miss":
                assert not play.info["grasp"]
                if tick == close + 50:
                    return
            if pull_start is not None and tick == pull_start + 7:
                assert grip.slip and grip.piece is None and play.info["peak"] > 0.01
                return
            if grip.piece is p:
                tilt.append(np.degrees(np.arccos(np.clip(e.d.xmat[p.body, 8], -1, 1))))
                heights.append((tick, p.filling_bottom(e.d) - 0.74, grip.load))
                if heights[-1][1] > 0.03:
                    samples.append((grip.load, grip.contact_z, grip.support))
            if tick % 10 == 0 and tick >= close - 40:
                n = crossings(p)
                if n:
                    hits.append((tick, n))
            if r and tick % 2 == 0 and tick >= close - 135:
                r.draw(play.camera, out)
                ff.stdin.write(out.read())
                if tick in (close // 2 * 2, close // 2 * 2 + 80, end // 2 * 2 - 10):
                    snapshot(out, f"outputs/{prefix}-pillow-{tick}.png")
                    play.camera.sensor = "wrist"
                    r.draw(play.camera, wrist, reuse_shadows=True)
                    snapshot(wrist, f"outputs/{prefix}-pillow-wrist-{tick}.png")
                    play.camera.sensor = None
    finally:
        if r:
            ff.stdin.close()
            assert ff.wait() == 0
    assert case == "lift", "Pull test never reached free suspension"
    travel = np.linalg.norm((e.d.xpos[p.body] - start)[:2])
    print("Peak angle", max(tilt, default=0), flush=True)
    print(e.robot, play.info, travel, heights[:1], heights[-1:], hits[:4], flush=True)
    assert play.info["success"] and not grip.slip and grip.piece is None
    assert not hits and not e.d.warning.number.any()
    assert heights[-1][0] - heights[0][0] + 1 == len(heights) > 145
    assert close - 35 <= heights[0][0] < close and heights[-1][0] >= (
        501 if e.robot == "taku" else end - 95
    )
    assert travel > 0.035 and abs(e.d.xpos[p.body, 2] - 0.775) < 0.004
    print(
        "Cover tension, jaw contact z and net support z (N)",
        np.median(samples, axis=0),
        flush=True,
    )
    print(
        "Clearance, median net support",
        max(h for _, h, _ in heights),
        np.median(samples, axis=0)[2],
        flush=True,
    )
    assert len(samples) > 50 and 0.7 < np.median(samples, axis=0)[2] < 1.1
    assert abs(np.mean(samples, axis=0)[2] - p.mass * 9.81) < 0.13
    if e.flat:
        assert max(tilt) > 15


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", choices=MODELS, default="taku")
    parser.add_argument("--flat", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    with Apartment(
        look_at_table=True, robot=args.robot, bench_pillow=True, flat=args.flat
    ) as e:
        play = Playback(e)
        if args.check:
            for case in ("lift", "miss", "pull"):
                test(play, case=case)
                print(case, "passed", flush=True)
        else:
            w, ctx = window(False)
            try:
                test(play, Renderer(ctx, e, (1920, 1080)))
            finally:
                glfw.terminate()
