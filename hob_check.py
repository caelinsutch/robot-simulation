"""Check cooktop support and reflected views."""

from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from realtime import (
    HOB_CORNERS,
    Apartment,
    Camera,
    Playback,
    Renderer,
    hob_camera,
    lens,
    snapshot,
    window,
)

folder = Path("outputs/hob")


def run(e):
    p = Playback(e, "busy", 18, 0.0)
    p.on_key(None, glfw.KEY_Y, 0, glfw.PRESS, glfw.MOD_SHIFT)
    m, d = e.m, e.d
    j = d.joint("free_counter_cup")
    j.qpos[:] = [2.008, 2.438, 1.05, 1, 0, 0, 0]
    mj.mj_forward(m, d)
    mj.mj_step(m, d, nstep=520)
    print("Mug settled at", j.qpos[:3], flush=True)
    assert 1.006 < j.qpos[2] < 1.013
    assert any(
        m.geom("cooktop").id in c.geom
        and m.body("counter_cup").id in m.geom_bodyid[c.geom]
        for c in d.contact
    )
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1440, 960))
        out = ctx.simple_framebuffer(r.size)
        c = p.camera
        for i, (eye, target, mm) in enumerate(
            [
                (c.eye, c.target, c.mm),
                ((2.38, 1.999, 1.21), (2.0, 2.43, 0.997), 40),
                ((2.31, 2.05, 1.21), (2.234, 2.38, 0.964), 48),
                ((1.36, 1.83, 1.24), (2.17, 2.5, 1.01), 26),
            ]
        ):
            c.eye = np.array(eye)
            c.target = np.array(target)
            c.mm = mm
            vp, _ = lens(c.eye, c.target, 10.125 / c.mm, 1.5)
            source, view = hob_camera(c.eye, vp)
            clip = HOB_CORNERS @ view.T
            np.testing.assert_allclose(
                clip[:, :2] / clip[:, 3:],
                [[-1, -1], [-1, 1], [1, -1], [1, 1]],
                atol=1e-6,
            )
            np.testing.assert_allclose((source[2] + eye[2]) * 0.5, 0.964)
            r.draw(c, out)
            snapshot(out, folder / f"after-{i}.png")
            assert ctx.error == "GL_NO_ERROR"
        saved = d.qpos.copy()
        d.qpos[:7] = [2.23, 1.58, 0, 0.70710678, 0, 0, 0.70710678]
        d.joint("head_yaw_joint").qpos[0] = 0
        d.joint("head_pitch_joint").qpos[0] = 0.29
        mj.mj_forward(m, d)
        sensor = Camera()
        sensor.sensor = "head"
        head = ctx.simple_framebuffer((640, 360))
        r.draw(sensor, head)
        snapshot(head, folder / "head.png")
        d.qpos[:] = saved
        mj.mj_forward(m, d)
        e.fragments.state[0, :3] = [2.48, 2.47, 1.02]
        for _ in range(12):
            e.fragments.step(e)
        np.testing.assert_allclose(e.fragments.state[0, 2], 0.964, atol=1e-6)
        tea = e.tea
        for _ in range(24):
            tea.feet.step(d, 0.02)
        assert tea.feet.current[1].top == 0.964
        e.traction.sync(d, tea)
        pair = m.pair("cooktop_counter_cup_foot_0").id
        assert m.pair_friction[pair, 0] < e.traction.dry[6, -1]
        print("Wet friction", m.pair_friction[pair, 0], flush=True)
        c.eye = np.array([2.245, 2.092, 1.273])
        c.target = np.array([2.042, 2.412, 0.964])
        c.mm = 44
        r.draw(c, out)

        def mirror():
            return (
                np.frombuffer(r.hob.read(), np.float16)
                .reshape(512, 960, 4)
                .astype(float)
            )

        old = mirror()
        j.qpos[:3] = [2.47, 2.63, 1.01]
        j.qvel[:] = 0.0
        mj.mj_forward(m, d)
        r.draw(c, out)
        new = mirror()
        # Visible reflection at the former mug position must disappear.
        delta = abs(old - new)[:, :, :3]
        assert np.isfinite(delta).all() and delta[95:176, 210:300].max() > 0.01
        snapshot(out, folder / "ring.png")
        tea.dry(3600)
        r.draw(c, out)
        snapshot(out, folder / "dry.png")
        # A 14 mL parcel reaches the glass within a few steps. Track mass as
        # it spreads to the front lip and falls onto the stone, 24 mm below.
        tea.emit(np.array([2.075, 2.292, 1.02]), np.zeros(3), 14e-6, "counter_cup")
        for i in range(76):
            tea.step(d, evaporation=False)
            total = sum(p[3] for p in tea.pools) + sum(p[2] for p in tea.air)
            np.testing.assert_allclose(total, 14e-6, rtol=1e-8, atol=1e-14)
            if i == 6:
                assert tea.pools and all(p[2] == 0.964 for p in tea.pools)
        volumes = [
            sum(p[3] for p in tea.pools if p[2] == z) * 1e6 for z in (0.964, 0.94)
        ]
        assert min(volumes) > 0
        print("Glass and stone mL", volumes, flush=True)
        c.eye = np.array([2.227, 2.014, 1.214])
        c.target = np.array([2.083, 2.283, 0.956])
        c.mm = 44
        r.draw(c, out)
        snapshot(out, folder / "spill.png")
        assert ctx.error == "GL_NO_ERROR"
    finally:
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    folder.mkdir(exist_ok=True, parents=True)
    with Apartment(look_at_table=True) as e:
        run(e)
