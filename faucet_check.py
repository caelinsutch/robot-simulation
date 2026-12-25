"""Matched sink views from the live renderer."""

from pathlib import Path

import glfw
import numpy as np

from realtime import Camera, Renderer, snapshot, window

FOLDER = Path("outputs/faucet")


def views(e, label):
    FOLDER.mkdir(parents=True, exist_ok=True)
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1440, 960))
        out = ctx.simple_framebuffer(r.size)
        for i, (eye, target, mm) in enumerate(
            [
                ((0.78, 1.76, 1.51), (0.22, 2.51, 1.045), 28),
                ((0.62, 2.01, 1.22), (0.23, 2.54, 0.916), 43),
                ((0.35, 2.067, 1.61), (0.23, 2.52, 0.762), 48),
                ((0.555, 2.557, 1.196), (0.265, 2.789, 1.051), 53),
                ((0.419, 2.363, 1.049), (0.23, 2.54, 1.135), 57),
            ]
        ):
            cam = Camera()
            cam.eye = np.array(eye)
            cam.target = np.array(target)
            cam.mm = mm
            r.draw(cam, out)
            snapshot(out, FOLDER / f"{label}-{i}.png")
            assert ctx.error == "GL_NO_ERROR"
    finally:
        ctx.release()
        glfw.terminate()


def setup(e):
    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    a = e.normalize(e.d.ctrl)
    for _ in range(7):
        e.step(a)
    return a


def verify(e):
    from tea import is_rinse
    from tea_check import balance

    t = e.tea.tap
    balance(e.tea)
    np.testing.assert_allclose(
        t.emitted + e.tea.expressed[1],
        t.drained
        + t.airborne
        + t.basket.volume
        + sum(b.volume[1]+b.vapor[1] for b in e.tea.boards)
        + e.tea.tray.volume[1]
        + e.tea.tray.vapor[1]
        + t.basin.volume[1]
        + t.basin.vapor[1]
        + t.delivered
        + t.absorbed
        + t.dishes.volume
        + t.dishes.vapor
        + t.dishes.outflow.sum()
        + sum(p[2] for p in e.tea.air if is_rinse(p[3]))
        + sum(p[3] for p in e.tea.clear_pools)
        + sum(v for _, v in t.flight),
        atol=1e-14,
    )
    assert np.isfinite(t.mesh()).all()
    assert not e.d.warning.number.any()


def interception(e):
    """Prescribe a towel across the jet and check finite capacity and overflow."""
    import mujoco as mj

    from faucet import NOZZLE, TRAVEL

    e.reset(seed=3, options={"mess": "busy", "layout": 18, "tap": 0.55})
    e.d.joint("mixer").qpos[0] = 0.55 * TRAVEL
    t = e.tea.tap
    w = e.tea.linens["towel"]
    w.piece.p[:, :2] = (w.node_uv - 0.5) * w.span + NOZZLE[:2]
    w.piece.p[:, 2] = 0.975
    for _ in range(40):
        t.step(e.m, e.d, e.tea)
        w.wick([])
        verify(e)
    assert t.caught and abs(t.jet_end - 0.975) < 1e-6
    assert t.absorbed > 1e-6 and not w.peak.any()
    np.testing.assert_allclose(w.water.sum(), t.absorbed, atol=1e-14)
    print("Towel retained / drained mL", t.absorbed * 1e6, t.drained * 1e6, flush=True)
    # Place a nearly full mug under the jet to exercise the capacity limit.
    e.reset(seed=3, options={"tap": 1.0})
    e.d.joint("mixer").qpos[0] = TRAVEL
    c = e.tea.cups[1]
    t = e.tea.tap
    j = e.d.joint("free_counter_cup")
    j.qpos[:3] = (0.23, 2.54, 0.811)
    j.qpos[3:] = [1, 0, 0, 0]
    mj.mj_forward(e.m, e.d)
    c.pos = j.qpos[:3].copy()
    for _ in range(75):
        t.step(e.m, e.d, e.tea)
        e.tea.step(e.d)
        verify(e)
    assert any(packet[3][0] == "overflow" for packet in e.tea.air)
    assert t.basin.volume[1] > 0 and t.drained > 0 and c.volume == c.capacity
    np.testing.assert_allclose(c.volume * c.clear, t.delivered)
    assert 0 < c.clear < 1
    print("Mixed mug / overflow mL", c.volume * 1e6, t.drained * 1e6, flush=True)
    # A rigid object above the drain receives momentum from the stream.
    j.qpos[:3] = (0.87, 2.53, 0.986)
    e.d.joint("object_pose").qpos[:3] = (0.23, 2.54, 0.82)
    mj.mj_forward(e.m, e.d)
    t.step(e.m, e.d, e.tea)
    assert t.body == e.m.geom_bodyid[e.block] and t.jet_end > 0.84
    e.d.qfrc_applied.fill(0)
    t.apply(e.m, e.d)
    np.testing.assert_allclose(e.d.qfrc_applied[e.adr + 2], -t.force)
    assert t.force > 0
    e.reset(seed=3)
    assert not e.tea.tap.emitted and not e.tea.tap.setting


def trial(e, movie=False):
    import mujoco as mj

    from grip_demo import encoder
    from realtime import Playback

    p = Playback(e, "busy", 18)
    p.on_key(None, glfw.KEY_K, 0, glfw.PRESS, 0)
    if movie:
        FOLDER.mkdir(exist_ok=True, parents=True)
        _, ctx = window(False)
        r = Renderer(ctx, e, (1440, 900))
        out = ctx.simple_framebuffer(r.size)
        ff = encoder(out, "Faucet")
        cam = Camera()
        head = Camera()
        head.sensor = "head"
        eye = ctx.simple_framebuffer((640, 360))
    try:
        for fill in (False, True):
            if fill:
                e.reset(seed=3, options={"serving": 0.0})
                j = e.d.joint("free_counter_cup")
                j.qpos[:3] = (0.23, 2.54, 0.816)
                j.qpos[3:] = [1, 0, 0, 0]
                mj.mj_forward(e.m, e.d)
            if movie:
                cam.eye = np.array(
                    [0.421, 2.129, 1.421] if fill else [0.818, 1.766, 1.453]
                )
                cam.target = np.array(
                    [0.23, 2.54, 0.865] if fill else [0.23, 2.546, 1.032]
                )
                cam.mm = 52 if fill else 29
            a = e.normalize(e.d.ctrl)
            t = e.tea.tap
            c = e.tea.cups[1]
            prev = 0
            for i in range(146):
                if i in (12, 104):
                    p.on_key(None, glfw.KEY_K, 0, glfw.PRESS, glfw.MOD_SHIFT)
                e.step(a)
                verify(e)
                if i == 17:
                    assert t.flight and not t.force
                if 44 <= i < 104:
                    np.testing.assert_allclose(t.emitted - prev, 2e-6)
                    assert t.force > 0.2
                    if fill:
                        assert t.caught and t.body == e.m.body(c.name).id
                        assert t.basket.volume == 0
                        assert 0.775 < t.jet_end < 0.835
                        np.testing.assert_allclose(
                            e.m.body(c.name).mass, 0.397 + 1000 * c.volume, atol=1e-9
                        )
                    else:
                        assert not t.caught and t.drained > 0
                        assert 0.0003 < t.basket.depth < 0.0008
                prev = t.emitted
                if movie and i % 2 == 0:
                    r.draw(cam, out)
                    ff.stdin.write(out.read())
                    if i in (6, 92, 144):
                        snapshot(out, FOLDER / f"{'mug' if fill else 'tap'}-{i}.png")
                    if not fill and i in (6, 92):
                        # Freeze the base pose to inspect the sink through Taku's optical camera.
                        saved = e.d.qpos.copy()
                        e.d.qpos[:7] = [0.24, 1.55, 0, 0.70710678, 0, 0, 0.70710678]
                        e.d.joint("head_yaw_joint").qpos[0] = 0
                        e.d.joint("head_pitch_joint").qpos[0] = 0.17
                        mj.mj_forward(e.m, e.d)
                        r.draw(head, eye)
                        snapshot(eye, FOLDER / f"head-{i}.png")
                        e.d.qpos[:] = saved
                        mj.mj_forward(e.m, e.d)
                    assert ctx.error == "GL_NO_ERROR"
            print(
                "fill",
                fill,
                "input / drain / cup mL",
                np.array([t.emitted, t.drained, t.delivered]) * 1e6,
                flush=True,
            )
            assert not t.flight and not t.opening and t.force == 0
            assert t.basket.volume == 0
            if fill:
                np.testing.assert_allclose(c.volume, t.emitted)
                assert c.clear > 0.999
            else:
                assert t.drained > 0.95 * t.emitted and t.basin.volume[1] > 0
                verify(e)
                e.tea.dry(3600)
                assert not t.basin.active
                verify(e)
    finally:
        if movie:
            ff.stdin.close()
            assert ff.wait() == 0
            ctx.release()
            glfw.terminate()


def lever(e):
    """Sweep a prescribed block against the lever, then remove it."""
    import mujoco as mj

    from faucet import PIVOT
    from realtime import Playback

    p = Playback(e, "busy", 18)
    p.on_key(None, glfw.KEY_K, 0, glfw.PRESS, 0)
    d = e.d
    m = e.m
    t = e.tea.tap
    p.camera.target = PIVOT + [0, 0, 0.075]
    p.pads = {}
    p.select((640, 360), (1280, 720))
    assert p.grab and m.body(p.grab[0]).name == "mixer"
    p.cursor = (640, 418)
    for _ in range(18):
        p.step()
    assert 0.44 < t.opening < 0.55
    e.reset(seed=3)
    t = e.tea.tap
    j = d.joint("object_pose")
    hits = 0
    pair = {e.block, m.geom("mixer_stem").id}
    for i in range(200):
        j.qpos[:] = [*(PIVOT + [0.009, 0.042 - i * 0.0004, 0.073]), 1, 0, 0, 0]
        j.qvel[:] = [0, -0.4, 0, 0, 0, 0]
        mj.mj_step(m, d)
        hits += sum(set(c.geom) == pair for c in d.contact)
        if i % 20 == 19:
            t.step(m, d, e.tea)
    assert hits and 0.6 < t.opening < 1 and not t.driving
    j.qpos[:3] = [0.6, 0.05, 0.92]
    j.qvel[:] = 0
    for i in range(30):
        mj.mj_step(m, d, nstep=20)
        t.step(m, d, e.tea)
        if i == 8:
            settled = t.opening
    assert abs(t.opening - settled) < 0.002 and t.drained > 30e-6
    verify(e)
    print(e.robot, "contact samples", hits, "held flow", t.opening, flush=True)
    if e.robot == "taku":
        mj.mj_forward(m, d)
        views(e, "lever")


if __name__ == "__main__":
    import sys

    from run import Apartment

    if "--lever" in sys.argv:
        for robot in ("taku", "so101", "piper"):
            with Apartment(look_at_table=True, robot=robot) as e:
                lever(e)
        sys.exit()
    with Apartment(look_at_table=True) as e:
        interception(e)
        trial(e, "--movie" in sys.argv)
