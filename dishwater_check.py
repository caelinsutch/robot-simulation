"""Place a used plate under the jet, measure the wash and capture its drying."""

import sys
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from faucet_check import verify
from grip_demo import encoder
from realtime import Apartment, Camera, Playback, Renderer, snapshot, window

FOLDER = Path("outputs/dishes")


def test(e, record):
    player = Playback(e)
    player.on_key(None, glfw.KEY_I, 0, glfw.PRESS, 0)
    j = e.d.joint("free_plate4")
    t = e.tea.tap
    w = t.dishes
    for _ in range(9):
        player.step()
    assert not w.volume
    player.on_key(None, glfw.KEY_K, 0, glfw.PRESS, glfw.MOD_SHIFT)
    for i in range(173):
        if i == 128:
            player.on_key(None, glfw.KEY_K, 0, glfw.PRESS, glfw.MOD_SHIFT)
        player.step()
        verify(e)
        if i in (0, 20, 48, 94, 140):
            print(
                i,
                t.body,
                t.jet_end,
                j.qpos[:3],
                w.volume * 1e6,
                w.cleaned[4].mean(),
                flush=True,
            )
        if i == 20:
            assert t.body == e.m.body("plate4").id and w.hit == 4
            assert w.cleaned[4, 52, 48] > 0.8
            assert w.cleaned[4, 52, 48] > w.cleaned[4, 52, 84] + 0.55
        if i % 2 == 0:
            record(i)
    mesh = next(w.surface())
    assert np.isfinite(mesh).all()
    np.testing.assert_allclose(np.linalg.norm(mesh[:, 3:6], axis=1), 1.0, atol=1e-6)
    assert w.pool.min() >= 0 and w.pool.max() < 0.018
    assert not t.flight and not t.force
    assert 0.00015 < w.volume < t.emitted and t.basin.volume[1] + t.drained > 0
    assert not w.cleaned[:4].any() and not w.depth[:4].any()
    force = e.d.qfrc_applied.copy()
    w.apply(e.m, e.d)
    np.testing.assert_allclose(
        (e.d.qfrc_applied - force)[e.m.joint("free_plate4").dofadr[0] + 2],
        -9810 * w.volume,
    )
    e.d.qfrc_applied[:] = force
    clean = w.cleaned.copy()
    plate = j.qpos.copy()
    # A prescribed tilt drains the free film, leaving pinned beads.
    j.qpos[2] += 0.145
    before = w.volume
    for k in range(55):
        a = min(0.22, k * 0.012)
        j.qpos[3:] = [np.cos(a), np.sin(a), 0, 0]
        mj.mj_forward(e.m, e.d)
        t.step(e.m, e.d, e.tea)
        e.tea.step(e.d)
        verify(e)
    print("retained mL after tilt", w.volume * 1e6, flush=True)
    assert 0 < w.volume < before * 0.15
    j.qpos[:] = plate
    mj.mj_forward(e.m, e.d)
    verify(e)
    for _ in range(32):
        player.step()
        verify(e)
    assert not e.tea.air and not e.tea.clear_pools
    e.tea.dry(48 * 3600)
    assert not w.volume and w.vapor > 0 and t.drained > 0
    verify(e)
    np.testing.assert_array_equal(clean, w.cleaned)
    dry = record(174)
    w.cleaned.fill(0.0)
    original = record(176)
    if dry is not None:
        delta = np.abs(dry.astype(int) - original)
        print("dry cleaned pixels", np.count_nonzero(delta.max(2) > 6), flush=True)
        assert np.count_nonzero(delta.max(2) > 6) > 500
    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    assert not e.tea.tap.dishes.cleaned.any()
    print("Rinse, gravity load, tilt, balance, drying and reset passed", flush=True)


def movie(e):
    FOLDER.mkdir(parents=True, exist_ok=True)
    _, ctx = window(False)
    ff = None
    try:
        r = Renderer(ctx, e, (1440, 960))
        out = ctx.simple_framebuffer(r.size)
        cam = Camera()
        cam.eye = np.array([0.40, 2.24, 1.167])
        cam.target = np.array([0.23, 2.53, 0.776])
        cam.mm = 52
        ff = encoder(out, "Plate-rinse")

        def record(i):
            r.draw(cam, out)
            assert ctx.error == "GL_NO_ERROR"
            if i in (0, 20, 48, 94, 140, 174, 176):
                snapshot(out, FOLDER / f"plate-{i}.png")
            pixels = out.read()
            if i < 174:
                ff.stdin.write(pixels)
            if i >= 174:
                return np.frombuffer(pixels, np.uint8).reshape(-1, 1440, 3)

        test(e, record)
    finally:
        if ff:
            ff.stdin.close()
            assert ff.wait() == 0
        ctx.release()
        glfw.terminate()


def camera():
    from PIL import Image

    from vision import VisionApartment

    FOLDER.mkdir(parents=True, exist_ok=True)
    with VisionApartment(sensors=("head",)) as v:
        e = v.unwrapped
        p = Playback(e)
        p.on_key(None, glfw.KEY_I, 0, glfw.PRESS, 0)
        p.on_key(None, glfw.KEY_K, 0, glfw.PRESS, glfw.MOD_SHIFT)
        for _ in range(89):
            p.step()
        # Inspect from the head camera with the base facing the sink.
        e.d.qpos[:7] = [0.24, 1.985, 0, np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
        e.d.joint("head_yaw_joint").qpos[0] = 0
        e.d.joint("head_pitch_joint").qpos[0] = 0.72
        mj.mj_forward(e.m, e.d)

        def capture(label):
            obs = v.observation(None)
            assert v.observation_space.contains(obs) and v.ctx.error == "GL_NO_ERROR"
            Image.fromarray(obs["head"]).save(FOLDER / f"head-{label}.png")
            return obs["head"].astype(int)

        full = capture("washed")
        w = e.tea.tap.dishes
        assert w.volume > 0.0001
        w.cleaned.fill(0)
        old = capture("dirty")
        delta = np.count_nonzero(abs(full - old).max(axis=2) > 3)
        print("Taku pixels changed by sauce removal", delta, flush=True)
        assert delta > 15


if __name__ == "__main__":
    if "--camera" in sys.argv:
        camera()
        sys.exit()
    with Apartment(look_at_table=True) as e:
        if "--movie" in sys.argv:
            movie(e)
        else:
            test(e, lambda i: None)
