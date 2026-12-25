"""Compare the hand-thrown vase pair from the counter and head camera."""

import sys
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from realtime import Apartment, Camera, Renderer, snapshot, window


def views(e, label):
    folder = Path("outputs/vases")
    folder.mkdir(parents=True, exist_ok=True)
    e.reset(seed=3, options={"mess": "busy", "layout": 7, "household": True})
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1440, 960))
        out = ctx.simple_framebuffer(r.size)
        c = Camera()
        for tag, eye, target, mm in [
            ("pair", (-0.17, 1.46, 1.44), (-0.435, 2.58, 1.11), 53),
            ("detail", (-0.75, 2.19, 1.39), (-0.52, 2.58, 1.226), 60),
            ("rim", (-0.477, 2.53, 1.61), (-0.52, 2.58, 1.27), 55),
        ]:
            c.eye = np.array(eye)
            c.target = np.array(target)
            c.mm = mm
            r.draw(c, out)
            snapshot(out, folder / f"{label}-{tag}.png")
        e.d.qpos[:7] = [-0.45, 1.60, 0, 0.70710678, 0, 0, 0.70710678]
        e.d.joint("head_yaw_joint").qpos[0] = 0
        e.d.joint("head_pitch_joint").qpos[0] = 0.18
        mj.mj_forward(e.m, e.d)
        c.sensor = "head"
        head = ctx.simple_framebuffer((640, 480))
        r.draw(c, head)
        snapshot(head, folder / f"{label}-head.png")
        from realtime import Playback

        play = Playback(e, "slight", 1, household=True)
        play.on_key(None, glfw.KEY_A, 0, glfw.PRESS, glfw.MOD_SHIFT)
        r.draw(play.camera, out)
        snapshot(out, folder / f"{label}-holder.png")
        assert ctx.error == "GL_NO_ERROR"
    finally:
        ctx.release()
        glfw.terminate()


def drop(e, render=False):
    """Release the existing maple spoon, narrow end first."""
    e.reset(seed=3, options={"mess": "busy", "layout": 7, "household": True})
    m, d = e.m, e.d
    vase = d.body("ceramic_vase_02.001")
    start = vase.xpos.copy()
    spoon = d.joint("free_spoon")
    # Rotate the handle down, with a slight lean toward the sink.
    angle = np.pi - 0.14
    spoon.qpos[:] = [-0.30, 2.58, 1.43, np.cos(angle / 2), 0, np.sin(angle / 2), 0]
    mj.mj_forward(m, d)
    if render:
        _, ctx = window(False)
        Path("outputs/vases").mkdir(parents=True, exist_ok=True)
        r = Renderer(ctx, e, (1280, 800))
        out = ctx.simple_framebuffer(r.size)
        cam = Camera()
        cam.eye = np.array([0.065, 1.875, 1.467])
        cam.target = np.array([-0.28, 2.58, 1.216])
        cam.mm = 33
        from grip_demo import encoder

        ff = encoder(out, "Vase-drop")
    try:
        hold = e.normalize(d.ctrl)
        hit = False
        for tick in range(80):
            e.step(hold)
            if render:
                r.draw(cam, out)
                assert ctx.error == "GL_NO_ERROR"
                ff.stdin.write(out.read())
                if tick in (0, 9, 79):
                    snapshot(out, Path("outputs/vases") / f"drop-{tick}.png")
            for c in d.contact:
                if set(m.geom_bodyid[c.geom]) == {
                    m.body("spoon").id,
                    m.body("ceramic_vase_02.001").id,
                }:
                    hit = True
        tip = d.body("spoon").xpos + d.body("spoon").xmat.reshape(3, 3) @ [
            0,
            -0.002,
            0.216,
        ]
        print(
            "Tip",
            tip,
            "vase drift",
            vase.xpos - start,
            "contact",
            hit,
            "speed",
            spoon.qvel[:3],
            flush=True,
        )
        assert (
            hit
            and 0.95 < tip[2] < 1.01
            and np.linalg.norm(tip[:2] - vase.xpos[:2]) < 0.07
        )
        assert np.linalg.norm(vase.xpos - start) < 0.006 and not d.warning.number.any()
    finally:
        if render:
            ff.stdin.close()
            assert ff.wait() == 0
            ctx.release()
            glfw.terminate()


def check(e):
    from appliance_check import check_selection
    from pantry import set_spoon
    from realtime import Playback
    from vases import PAIR

    play = Playback(e, "slight", 1, household=True)
    m, d = e.m, e.d
    play.on_key(None, glfw.KEY_A, 0, glfw.PRESS, glfw.MOD_SHIFT)
    check_selection(play, d.body("spoon").xpos + [0, 0, 0.015], "spoon")
    group = np.array([0, 0, 0, 1, 0, 0], np.uint8)
    gid = np.zeros(1, np.int32)

    def probe(point, axis):
        distance = mj.mj_ray(m, d, point, axis, group, 1, -1, gid)
        assert distance > 0 and m.geom_bodyid[gid[0]] == m.body(name).id, (
            name,
            point,
            axis,
            distance,
        )
        return distance

    set_spoon(d, "tidy", 0)
    mj.mj_forward(m, d)
    for name, (center, h, mass) in PAIR.items():
        assert m.body(name).mass[0] == mass
        # mj_ray skips zero-alpha collision meshes even when group 3 is selected.
        mask = (m.geom_bodyid == m.body(name).id) & (m.geom_group == 3)
        m.geom_rgba[mask, 3] = 1
        base = np.array(center) - [0, 0, h / 2]
        gap = probe(base + [0, 0, h + 0.01], np.array([0.0, 0.0, -1.0]))
        print(name, "inner depth mm", round((gap - 0.01) * 1000, 2))
        assert 0.937 * h < gap - 0.01 < 0.962 * h
        for radial in np.linspace(0.001, 0.072, 12):
            d0 = probe(
                base + [radial * h / 0.37, 0, h + 0.01], np.array([0.0, 0.0, -1.0])
            )
            assert abs(d0 - gap) < 0.006
        for angle in np.arange(52) * np.pi / 26 + 0.007:
            axis = np.array([np.cos(angle), np.sin(angle), 0.0])
            for z, inner, outer in [(230.9, 121.8, 130.7), (322.8, 75.9, 81.4)]:
                at = base + [0, 0, z * h / 370]
                inside = probe(at, axis)
                outside = 0.16 - probe(at + axis * 0.16, -axis)
                assert abs(inside * 370 / h - inner) < 3, (
                    name,
                    angle,
                    z,
                    inside * 370 / h,
                )
                assert abs(outside * 370 / h - outer) < 2, (
                    name,
                    angle,
                    z,
                    outside * 370 / h,
                )
        m.geom_rgba[mask, 3] = 0
    count = 0
    for seed in range(200):
        set_spoon(d, "slight", seed)
        mj.mj_forward(m, d)
        if d.body("spoon").xpos[0] > 0:
            continue
        count += 1
        assert all(
            m.body("spoon").id not in m.geom_bodyid[c.geom] for c in d.contact
        ), seed
    print(count, "upright spoon starts clear", flush=True)
    assert 0 < count < 200
    set_spoon(d, "slight", 1)
    mj.mj_forward(m, d)
    for _ in range(40):
        mj.mj_step(m, d, nstep=e.skip)
    assert any(
        set(m.geom_bodyid[c.geom])
        == {m.body("spoon").id, m.body("ceramic_vase_02.001").id}
        for c in d.contact
    )
    assert not d.warning.number.any()


if __name__ == "__main__":
    with Apartment(look_at_table=True) as env:
        if "--check" in sys.argv:
            check(env)
        elif "--drop" in sys.argv:
            drop(env, "--movie" in sys.argv)
        else:
            views(env, sys.argv[1] if len(sys.argv) > 1 else "after")
