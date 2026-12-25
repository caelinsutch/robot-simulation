"""Brush each large plant with the free cube under a bounded external force."""

import argparse
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from canopy import COUNTS
from realtime import Apartment, Camera, Renderer, snapshot, window

# Exposed blades near the window, counter edge and end of the sofa.
TESTS = {
    28: (
        (-0.909, 2.109, 1.314),
        (0.0, 0.223, 0.0),
        (-0.55, 1.96, 1.423),
        (-0.98, 2.35, 1.298),
    ),
    26: (
        (-1.935, -2.154, 1.054),
        (-0.226, 0.0, 0.0),
        (-1.63, -2.598, 1.248),
        (-2.165, -2.155, 1.104),
    ),
    30: (
        (-1.55, 1.219, 0.478),
        (-0.226, 0.0, 0.0),
        (-1.38, 0.715, 0.633),
        (-1.78, 1.223, 0.43),
    ),
}


def drag(e):
    from realtime import Playback

    p = Playback(e, "busy", 18)
    p.pads = {}
    p.camera.eye, p.camera.target = map(np.array, TESTS[28][2:])
    p.camera.sensor = None
    p.camera.mm = 34
    for y in range(130, 600, 8):
        p.select((640, y), (1280, 720))
        if p.grab and e.m.body(p.grab[0]).name.startswith("blade_28_"):
            break
        p.grab = None
    assert p.grab
    bid, _, start, _ = p.grab
    addr = e.m.jnt_qposadr[e.m.body_jntadr[bid]]
    p.cursor = (start[0] + 235, start[1] + 50)
    for _ in range(10):
        p.step()
    bent = np.linalg.norm(e.d.qpos[addr : addr + 2])
    p.grab = None
    for _ in range(50):
        p.step()
    final = np.linalg.norm(e.d.qpos[addr : addr + 2])
    print(e.robot, "drag degrees", np.degrees([bent, final]), flush=True)
    assert bent > 0.035 and final < 0.02 and not e.d.warning.number.any()


def brush(e, key, record=None):
    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    m, d = e.m, e.d
    cube = d.joint("object_pose")
    start, delta, *_ = map(np.array, TESTS[key])
    cube.qpos[:] = [*start, 1, 0, 0, 0]
    cube.qvel[:] = 0.0
    mj.mj_forward(m, d)
    body = d.body("cube")
    block = m.geom("block").id
    joints = [
        m.joint(f"bend_{key}_{i}_{j}").qposadr[0]
        for i in range(COUNTS[key])
        for j in (0, 1)
    ]
    ids = {m.geom(f"lamina_{key}_{i}").id for i in range(COUNTS[key])}
    touched = set()
    samples = []
    for frame in range(56):
        for j in range(10):
            t = (frame + j * 0.1) / 25
            amount = 0.5 - 0.5 * np.cos(2 * np.pi * np.clip((t - 0.06) / 1.12, 0, 1))
            goal = start + delta * amount
            body.xfrc_applied[:3] = np.clip(
                125 * (goal - body.xpos) - 5 * cube.qvel[:3] + [0, 0, 0.065 * 9.81],
                -4,
                4,
            )
            body.xfrc_applied[3:] = (
                -0.038 * cube.qpos[4:] * np.sign(cube.qpos[3]) - 0.0015 * cube.qvel[3:]
            )
            mj.mj_step(m, d, nstep=4)
            for pair in d.contact.geom:
                if block in pair:
                    touched.update(ids.intersection(pair))
            samples.append(np.linalg.norm(d.qpos[joints].reshape(-1, 2), axis=1))
        if record:
            record(frame)
    samples = np.asarray(samples)
    peak = samples.max()
    residual = samples[-1].max()
    print(
        key,
        "leaf contacts",
        len(touched),
        "peak, residual degrees",
        np.degrees([peak, residual]),
        flush=True,
    )
    assert (
        touched
        and 0.07 < peak < 0.88
        and residual < 0.036
        and not d.warning.number.any()
    )
    assert np.count_nonzero(samples.max(0) > 0.04) < COUNTS[key] / 2


def movie(e, key):
    from grip_demo import encoder

    _, ctx = window(False)
    ff = None
    try:
        r = Renderer(ctx, e, (1440, 960))
        out = ctx.simple_framebuffer(r.size)
        cam = Camera()
        cam.eye, cam.target = map(np.array, TESTS[key][2:])
        cam.mm = 34
        ff = encoder(out, f"Leaf-brush-{key}")

        def record(i):
            r.draw(cam, out)
            if i in (0, 15, 21, 55):
                snapshot(out, Path(f"outputs/plants/brush-{key}-{i}.png"))
            ff.stdin.write(out.read())
            assert ctx.error == "GL_NO_ERROR"

        brush(e, key, record)
    finally:
        ctx.release()
        glfw.terminate()
        if ff:
            ff.stdin.close()
            assert ff.wait() == 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--movie", type=int, choices=TESTS)
    args = p.parse_args()
    Path("outputs/plants").mkdir(exist_ok=True, parents=True)
    with Apartment(look_at_table=True) as e:
        if args.movie:
            movie(e, args.movie)
        else:
            drag(e)
            for k in TESTS:
                brush(e, k)
