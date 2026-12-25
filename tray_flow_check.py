"""Tilt the mug over a tray, then tip that tray and trace the escaping tea."""

from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from faucet_check import verify
from grip_demo import encoder
from realtime import Apartment, Camera, Renderer, snapshot, window
from tea_check import balance


def scene(e, frame):
    d = e.d
    mug = d.joint("free_counter_cup").qpos
    tray = d.joint("free_tray").qpos
    angle = 1.19 * np.clip((frame - 4) / 19, 0, 1) * np.clip((50 - frame) / 16, 0, 1)
    mug[:] = [0.565, 0.086, 0.932, np.cos(angle / 2), 0, np.sin(angle / 2), 0]
    if frame > 50:
        move = np.clip((frame - 50) / 19, 0, 1)
        mug[1] += 0.263 * move
        mug[0] += 0.052 * move
        mug[2] -= 0.146 * np.clip((frame - 69) / 16, 0, 1)
    tilt = 1.47 * np.clip((frame - 90) / 32, 0, 1)
    tray[:] = [
        0.72,
        0.08,
        0.75 + 0.155 * np.sin(tilt),
        np.cos(tilt / 2),
        0,
        np.sin(tilt / 2),
        0,
    ]
    mj.mj_forward(e.m, d)


def check(e, movie):
    e.reset(seed=3)
    t = e.tea
    tray = t.tray
    scene(e, 0)
    t.cups[1].pos = e.d.body("counter_cup").xpos.copy()
    if movie:
        _, ctx = window(False)
        r = Renderer(ctx, e, (1160, 870))
        out = ctx.simple_framebuffer(r.size)
        c = Camera()
        c.eye = np.array([1.11, -0.532, 1.264])
        c.target = np.array([0.747, 0.08, 0.858])
        c.mm = 36
        ff = encoder(out, "Tray-spill")
    try:
        for j in range(180):
            scene(e, j)
            t.step(e.d)
            balance(t)
            assert np.isfinite(t.mesh()).all()
            assert tray.depth.min() >= -1e-12
            if j in (30, 72, 98, 118, 150, 179):
                print(
                    j,
                    "mL on tray, airborne, on table",
                    np.round(
                        1e6
                        * np.array(
                            [
                                tray.volume[0],
                                sum(p[2] for p in t.air),
                                sum(p[3] for p in t.pools),
                            ]
                        ),
                        3,
                    ),
                    flush=True,
                )
            if j == 72:
                assert not t.air and not t.pools and tray.volume[0] > 20e-6
                wet = tray.volume[0]
                force = e.d.qfrc_applied.copy()
                tray.apply(e.m, e.d)
                np.testing.assert_allclose(
                    e.d.joint("free_tray").qfrc_applied[2], -9810 * wet
                )
                e.d.qfrc_applied[:] = force
            if movie and j % 2 == 0:
                r.draw(c, out)
                assert ctx.error == "GL_NO_ERROR"
                ff.stdin.write(out.read())
                if j in (30, 72, 114, 150):
                    snapshot(out, Path(f"outputs/tray/spill-{j}.png"))
        assert sum(p[3] for p in t.pools if p[2] == 0.74) > wet * 0.25
        assert 0 < tray.volume[0] < wet
        t.dry(3600 * 168)
        balance(t)
        assert not tray.active and tray.stain.max() > 0
        if movie:
            scene(e, 86)
            tray.pose(e.d)
            r.draw(c, out)
            snapshot(out, Path("outputs/tray/dried.png"))
    finally:
        if movie:
            ff.stdin.close()
            assert ff.wait() == 0
            ctx.release()
            glfw.terminate()


def mixed(e):
    e.reset(seed=3)
    t = e.tea
    d = e.d
    tray = d.joint("free_tray").qpos
    start = tray.copy()
    pos = start[:3] + [0.041, 0.025, 0.091]
    t.tap.emitted = 38.0e-6
    t.emit(pos, np.zeros(3), t.tap.emitted, ("spray", 0, "rinse"))
    t.cups[0].volume -= 64e-6
    t.emit(pos, np.zeros(3), 64e-6, "cup")
    for j in range(18):
        t.step(d, evaporation=False)
        verify(e)
    np.testing.assert_allclose(t.tray.volume, [64e-6, 38e-6])
    assert not t.pools and not t.clear_pools
    # Translate and yaw the tray. Both wet mesh and mass stay on the liner.
    old = t.tray.mesh()
    tray[:2] += [0.061, -0.026]
    tray[3:] = [np.cos(0.29), 0, 0, np.sin(0.29)]
    mj.mj_forward(e.m, d)
    t.tray.pose(d)
    local = (t.tray.mesh()[:, :3] - tray[:3]) @ t.tray.rot
    np.testing.assert_allclose(local, old[:, :3] - start[:3], atol=1e-12)
    for j in range(130):
        a = 1.45 * min(1.0, j / 35)
        tray[2] = 0.75 + 0.152 * np.sin(a)
        tray[3:] = [np.cos(a / 2), 0, np.sin(a / 2), 0]
        mj.mj_forward(e.m, d)
        t.step(d)
        verify(e)
        assert np.isfinite(t.mesh()).all()
    assert t.pools and t.clear_pools
    print("mixed retained mL", t.tray.volume * 1e6, flush=True)
    t.dry(3600 * 168)
    verify(e)
    assert not t.tray.active
    e.reset(seed=3)
    assert not e.tea.tray.stain.any()


def push(e):
    """Give the wet tray a short horizontal impulse in the live scene."""
    e.reset(seed=3, options={"household": True, "mess": "busy", "layout": 18})
    t = e.tea
    action = e.normalize(e.d.ctrl)
    for _ in range(12):
        e.step(action)
    start = t.tray.center.copy()
    source = t.tray.center + t.tray.rot @ np.array([0.046, -0.051, 0.071])
    t.cups[0].volume -= 18e-6
    t.emit(source, np.zeros(3), 18e-6, "cup")
    for k in range(36):
        e.d.xfrc_applied[e.tray_body, 0] = 28.0 if 14 <= k < 17 else 0.0
        _, reward, done, trunc, _ = e.step(action)
        assert not done and not trunc and not reward
        balance(t)
        if k == 13:
            assert t.tray.volume[0] > 17.9e-6
        if t.tray.active:
            local = (t.tray.mesh()[:, :3] - t.tray.center) @ t.tray.rot
            assert np.max(abs(local[:, :2])) <= 0.125001
    shift = t.tray.center[0] - start[0]
    print("forced slide mm", 1e3 * shift, "retained mL", 1e6 * t.tray.volume[0])
    assert shift > 0.005 and not e.d.warning.number.any()


if __name__ == "__main__":
    import sys

    Path("outputs/tray").mkdir(exist_ok=True, parents=True)
    with Apartment(look_at_table=True) as env:
        check(env, "--movie" in sys.argv)
        mixed(env)
        push(env)
