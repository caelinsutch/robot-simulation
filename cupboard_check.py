"""Shelf clearance, door motion and staged camera captures."""

import sys
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

import cupboard
from realtime import Camera, Renderer, snapshot, window
from run import Apartment


def views(e):
    folder = Path("outputs/cupboard")
    folder.mkdir(exist_ok=True, parents=True)
    e.reset(seed=3, options={"mess": "busy", "layout": 18, "household": True})
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1440, 960))
        out = ctx.simple_framebuffer(r.size)
        c = Camera()
        for tag, eye, target, mm, doors in [
            ("dishes", (-0.12, 1.47, 1.82), (-0.35, 2.72, 1.86), 47, [2, 3]),
            ("pantry", (-1.28, 1.37, 1.87), (-1.20, 2.7, 1.98), 40, [0, 1]),
            ("tea", (-1.08, 1.94, 1.99), (-0.94, 2.69, 1.99), 54, [0, 1]),
            ("wide", (-0.48, -0.69, 1.61), (-0.68, 2.59, 1.63), 32, [0, 1, 2, 3]),
        ]:
            for i in range(4):
                e.d.joint(f"door{i}").qpos[0] = 1.46 if i in doors else 0.0
            mj.mj_forward(e.m, e.d)
            c.eye = np.array(eye)
            c.target = np.array(target)
            c.mm = mm
            r.draw(c, out)
            snapshot(out, folder / f"{tag}.png")
        e.d.qpos[:7] = [-0.16, 1.37, 0, 0.70710678, 0, 0, 0.70710678]
        e.d.joint("head_yaw_joint").qpos[0] = 0
        e.d.joint("head_pitch_joint").qpos[0] = -0.49
        mj.mj_forward(e.m, e.d)
        c.sensor = "head"
        head = ctx.simple_framebuffer((640, 480))
        r.draw(c, head)
        snapshot(head, folder / "head.png")
        assert ctx.error == "GL_NO_ERROR"
    finally:
        ctx.release()
        glfw.terminate()


def check(e):
    from joinery import pull

    e.reset(seed=3)
    m, d = e.m, e.d
    names = [name for name, _ in cupboard.layout("tidy", 0)]
    ids = [m.body(name).id for name in names]
    for level in ("tidy", "slight", "busy"):
        for seed in range(32):
            for name, q in cupboard.layout(level, seed):
                d.joint("free_" + name).qpos[:] = q
            mj.mj_forward(m, d)
            for c in d.contact:
                if any(m.geom_bodyid[g] in ids for g in c.geom):
                    assert c.dist >= -1e-6, (
                        seed,
                        level,
                        c.dist,
                        [m.body(m.geom_bodyid[g]).name for g in c.geom],
                    )
    print("96 cupboard layouts clear", flush=True)
    e.reset(seed=3, options={"mess": "busy", "layout": 18, "household": True})
    initial = d.xpos[ids].copy()
    a = e.normalize(d.ctrl)
    for tick in range(155):
        for i in range(4):
            pull(d, f"door{i}", 1.48 if tick < 78 else 0.0)
        e.step(a)
        if tick == 77:
            assert all(d.joint(f"door{i}").qpos[0] > 1.42 for i in range(4))
    assert all(abs(d.joint(f"door{i}").qpos[0]) < 0.001 for i in range(4))
    drift = np.linalg.norm(d.xpos[ids] - initial, axis=1)
    print(f"Peak displacement after closing {1000 * drift.max():.3f} mm", flush=True)
    assert drift.max() < 0.0006 and not d.warning.number.any()


def picking(e):
    from realtime import Playback, lens

    play = Playback(e, "busy", 18, household=True)
    for i in range(4):
        e.d.joint(f"door{i}").qpos[0] = 1.46
    mj.mj_forward(e.m, e.d)
    for name, mod in (
        ("stored_plate3", 0),
        ("stored_mug4", 0),
        ("tin6", glfw.MOD_SHIFT),
    ):
        play.on_key(None, glfw.KEY_N, 0, glfw.PRESS, mod)
        cam = play.camera
        vp, _ = lens(cam.eye, cam.target, 10.125 / cam.mm, 16 / 9)
        start = e.d.body(name).xpos.copy()
        pos = vp @ np.r_[start, 1.0]
        cursor = np.array([800.0, 450.0]) + pos[:2] / pos[3] * [800, -450]
        assert np.all((cursor > 0) & (cursor < [1600, 900]))
        play.grab = None
        play.select(cursor, (1600, 900))
        assert play.grab and play.grab[0] == e.m.body(name).id, (name, play.grab)
    play.cursor = cursor - [0, 45]
    for _ in range(22):
        play.step()
    lift = e.d.body(name).xpos[2] - start[2]
    print(f"Tin lift {1000 * lift:.1f} mm", flush=True)
    assert 0.023 < lift < 0.09
    play.grab = None
    for _ in range(35):
        play.step()
    assert (
        abs(e.d.body(name).xpos[2] - start[2]) < 0.001 and not e.d.warning.number.any()
    )


if __name__ == "__main__":
    with Apartment(look_at_table=True) as env:
        if "--pick" in sys.argv:
            picking(env)
        elif "--physics" in sys.argv:
            check(env)
        else:
            views(env)
