"""Inspect the sheet through a hinge sweep, shuffles and the head camera."""

from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from appliances import JOINTS, X
from realtime import Apartment, Camera, Renderer, snapshot, window
from shopping_list import geometry, placement


def check(e):
    folder = Path("outputs/refrigerator")
    folder.mkdir(exist_ok=True, parents=True)
    for seed in range(128):
        p = geometry(seed)[0][:, :3]
        assert (p[:, 1] < 2.123).all()
        assert p[:, 0].min() > X + 0.09 and p[:, 0].max() < X + 0.38

    def reset(level, seed):
        e.reset(seed=3, options={"mess": level, "layout": seed})

    reset("busy", 18)
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1200, 900))
        out = ctx.simple_framebuffer(r.size)
        c = Camera()
        key = "doorChillR"

        def view(name, turn=0.0, head=False):
            e.d.joint(key).qpos[0] = turn
            mj.mj_forward(e.m, e.d)
            body = e.d.body(key)
            a = body.xmat.reshape(3, 3)
            x, z, _ = placement(e.note_layout if e.note_layout is not None else 18)
            c.target = body.xpos + a @ (np.array([X + x, 2.123, z]) - JOINTS[key])
            c.eye = c.target + a @ np.array([0.143, -0.388, 0.012])
            c.mm = 43
            c.sensor = "head" if head else None
            fb = ctx.simple_framebuffer((640, 360)) if head else out
            r.draw(c, fb)
            snapshot(fb, folder / f"note-{name}.png")
            assert ctx.error == "GL_NO_ERROR"
            if e.note_layout is not None:
                i = next(i for i, *_, mode in r.draws if mode == -22)
                mesh = np.frombuffer(r.note.vertices.read(), "f").reshape(-1, 8)
                world = (
                    mesh[:, :3] @ e.d.geom_xmat[i].reshape(3, 3).T + e.d.geom_xpos[i]
                )
                desired = (
                    body.xpos + (geometry(e.note_layout)[0][:, :3] - JOINTS[key]) @ a.T
                )
                np.testing.assert_allclose(world, desired, atol=1.0e-6)
            return np.frombuffer(fb.read(), np.uint8).astype(int)

        before = view("18")
        view("swing", 0.83)
        reset("tidy", 18)
        clean = view("tidy")
        assert not any(r.note.vertices.read())
        assert np.sum(abs(before - clean) > 15) > 200000
        reset("slight", 7)
        alternate = view("7")
        assert np.sum(abs(before - alternate) > 15) > 50000
        reset("busy", 18)
        np.testing.assert_array_equal(before, view("replay"))
        e.d.qpos[:7] = [-2.06, 1.22, 0, 0.70710678, 0, 0, 0.70710678]
        e.d.joint("head_yaw_joint").qpos[0] = 0
        e.d.joint("head_pitch_joint").qpos[0] = -0.43
        view("head", head=True)
        print(
            "Clearance, hinge attachment, tidy removal, layout variation and pixel replay passed."
        )
    finally:
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    with Apartment(look_at_table=True) as env:
        check(env)
