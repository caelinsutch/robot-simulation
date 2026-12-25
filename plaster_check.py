"""Inspect painted surfaces at room scale and in raking daylight."""

import argparse
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

import entry_finish
from realtime import Apartment, Camera, Playback, Renderer, snapshot, window


def geometry():
    for v, f in [
        entry_finish.panels(),
        entry_finish.panels(True),
        entry_finish.lever(),
    ]:
        a, b, c = v[f, :3].transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        assert np.all(np.sum(normals * v[f, 3:6].mean(axis=1), axis=1) > 0)
        np.testing.assert_allclose(np.linalg.norm(v[:, 3:6], axis=1), 1, atol=1e-6)


def contacts(e):
    e.reset(seed=3)
    m, d = e.m, e.d

    def distance(point, name):
        d.joint("object_pose").qpos[:] = [*point, 1, 0, 0, 0]
        mj.mj_forward(m, d)
        return mj.mj_geomDistance(m, d, e.block, m.geom(name).id, 0.2, None)

    assert distance((3.31, 0.57, 1.061), "entry_lever") < 0
    assert distance((3.31, 0.488, 1.061), "entry_spindle") < 0
    assert distance((3.367, 0.57, 1.025), "entry_lever") > 0
    for door in (False, True):
        for idx, (east, wall, u, z, w2, h2) in enumerate(entry_finish.layout(door)):
            for side in (-1, 1):
                for vertical in (False, True):
                    x = wall - 0.041 if east else wall + 0.041
                    y = u + (w2 - 0.014) * side if vertical else u
                    p = (x, y, z if vertical else z + (h2 - 0.014) * side)
                    if not east:
                        p = (p[1], p[0], p[2])
                    assert (
                        distance(p, f"molding_{int(door)}_{idx}_{side}_{int(vertical)}")
                        < 0
                    )
    # Along the normal, the lever leaves a clear gap behind the grip.
    axis = m.geom("entry_lever").id
    clearance = mj.mj_geomDistance(m, d, axis, m.geom("entry_door").id, 0.2, None)
    assert 0.040 < clearance < 0.043
    print(
        e.robot,
        "56 rail contacts, lever, spindle, grip gap mm",
        clearance * 1000,
        flush=True,
    )


def views(e):
    p = Playback(e, "busy", 18, household=True)
    for _ in range(10):
        p.step()
    _, ctx = window(False)
    outdir = Path("outputs/plaster")
    outdir.mkdir(exist_ok=True, parents=True)
    try:
        r = Renderer(ctx, e, (1440, 960))
        out = ctx.simple_framebuffer(r.size)
        c = Camera()
        for name, eye, target, mm in [
            ("entry", (1.71, -0.64, 1.36), (3.44, 0.75, 1.09), 28),
            ("panels", (2.09, -0.60, 0.77), (3.45, -1.4, 0.55), 32),
            ("base", (2.97, -0.71, 0.285), (3.441, -1.053, 0.172), 43),
            ("handle", (2.984, 0.189, 1.22), (3.391, 0.528, 1.035), 43),
            ("table", (0.02, 0.325, 1.48), (1.56, -0.6, 0.91), 27),
            ("head", None, None, None),
        ]:
            if eye:
                c.sensor = None
                c.eye = np.array(eye)
                c.target = np.array(target)
                c.mm = mm
            else:
                c.sensor = "head"
                out = ctx.simple_framebuffer((640, 480))
            r.draw(c, out)
            path = outdir / f"after-{name}.png"
            snapshot(out, path)
            assert ctx.error == "GL_NO_ERROR"
            print(path, flush=True)
    finally:
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--robot", default="taku")
    args = parser.parse_args()
    geometry()
    with Apartment(look_at_table=True, robot=args.robot) as e:
        contacts(e)
        if args.render:
            views(e)
