"""Exercise the door via viewer picking, pointer forces and actual contacts."""

import argparse
from pathlib import Path

import glfw
import numpy as np

from grip_demo import encoder
from plaster_check import contacts, geometry
from realtime import Apartment, Camera, Playback, Renderer, lens, snapshot, window


def pick(p, key, body):
    m, d = p.env.m, p.env.d
    cam = p.camera
    matrix, _ = lens(cam.eye, cam.target, 10.125 / cam.mm, 16 / 9)
    q = matrix @ np.r_[d.geom(key).xpos, 1.0]
    xy = q[:2] / q[3] * [640, -360] + [640, 360]
    p.grab = None
    p.select(xy, (1280, 720))
    assert p.grab and m.body(p.grab[0]).name == body, (p.grab, key, xy)
    return xy


def cycle(e, movie):
    p = Playback(e, "busy", 18, household=True)
    p.on_key(None, glfw.KEY_Q, 0, glfw.PRESS, 0)
    m, d = e.m, e.d
    folder = Path("outputs/entry")
    if movie:
        folder.mkdir(exist_ok=True, parents=True)
        _, ctx = window(False)
        r = Renderer(ctx, e, (1152, 720))
        out = ctx.simple_framebuffer(r.size)
        ff = encoder(out, "Entry")
        close = Camera()
        close.sensor = None
        close.eye = np.array([2.88, 0.208, 1.18])
        close.target = np.array([3.37, 0.537, 1.037])
        close.mm = 37
    latched = 0
    try:
        for k in range(226):
            if k in [0, 201]:
                start = pick(p, "entry_door", "entry")
            if k == 16:
                start = pick(p, "entry_lever", "lever")
            if k < 16:
                p.cursor = start + [-130, 0]
            elif k < 85:
                p.cursor = start + [-190 if k >= 31 else 0, 130 if k < 51 else 0]
            elif k < 108:
                p.cursor = start.copy()
            elif k < 190:
                p.cursor = start + [165, 0]
            elif k < 201:
                p.grab = None
            else:
                p.cursor = start + [-135, 0]
            p.step()
            a, h, x = [float(d.joint(n).qpos[0]) for n in ("entry", "lever", "bolt")]
            if k in [0, 15, 30, 52, 70, 84, 105, 130, 165, 190, 225]:
                print(
                    k,
                    "door and grip degrees, bolt mm",
                    np.round([np.degrees(a), np.degrees(h), 1000 * x], 3),
                    flush=True,
                )
            if k in [15, 225]:
                assert 0.001 < a < 0.004 and any(
                    m.geom("strike").id in c.geom for c in d.contact
                )
                latched += 1
            if k == 30:
                assert h > 0.35 and x > 0.010
            if k == 70:
                assert abs(h) < 0.01 and x < 0.001
            if k == 105:
                assert a > 1.35
            if k == 190:
                assert abs(a) < 0.004
            assert not d.warning.number.any()
            if movie and k % 2 == 0:
                cam = close if k <= 34 else p.camera
                r.draw(cam, out)
                assert ctx.error == "GL_NO_ERROR"
                ff.stdin.write(out.read())
                if k in [0, 30, 52, 70, 104, 190]:
                    snapshot(out, folder / f"motion-{k}.png")
        assert latched == 2
    finally:
        if movie:
            ff.stdin.close()
            assert ff.wait() == 0
            ctx.release()
            glfw.terminate()
    e.reset(seed=3)
    assert all(d.joint(n).qpos[0] == 0 for n in ("entry", "lever", "bolt"))
    print("reset", e.robot, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--movie", action="store_true")
    parser.add_argument("--robot", default="taku")
    args = parser.parse_args()
    geometry()
    with Apartment(look_at_table=True, robot=args.robot) as e:
        contacts(e)
        cycle(e, args.movie)
