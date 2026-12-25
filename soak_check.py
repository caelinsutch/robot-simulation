"""Pour from a free kitchen mug using external forces, then lift the dish towel."""

import argparse
from pathlib import Path

import glfw
import numpy as np

from grip_demo import encoder
from realtime import Apartment, Playback, Renderer, snapshot, window
from tea_check import balance


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def routing(e):
    """Force two fabrics into one ray, with the towel nearer the emitter."""
    e.reset(seed=3, options={"mess": "busy", "layout": 18, "cloth": True})
    tea = e.tea
    w = tea.linens["towel"]
    n = tea.linens["napkin"]
    for fabric, height in ((w, 1.007), (n, 0.984)):
        fabric.piece.p[:, :2] = (fabric.node_uv - 0.5) * fabric.span + [1.12, 2.41]
        fabric.piece.p[:, 2] = height
    origin = np.array([1.12, 2.41, 1.022])
    velocity = np.array([0.0, 0.0, -5.0])
    tea.emit(origin, velocity, 1e-7, "test")
    tea.step(e.d, evaporation=False)
    assert w.active and not n.active
    np.testing.assert_allclose(w.water.sum(), 1e-7)
    w.water.fill(w.capacity)
    tea.emit(origin, velocity, 1e-7, "test")
    tea.step(e.d, evaporation=False)
    np.testing.assert_allclose(n.water.sum(), 1e-7)
    # Neither layer can intercept a parcel through the solid slab.
    for cloth in (w, n):
        cloth.piece.p[:, 2] = 0.87
    for dx in (-0.05, 0.05):
        tea.emit(origin + [dx, 0, 0], velocity * 2, 1e-6, "test")
    tea.step(e.d, evaporation=False)
    assert len(tea.pools) == 2 and all(pool[2] == 0.94 for pool in tea.pools)
    np.testing.assert_allclose(sum(pool[3] for pool in tea.pools), 2e-6)
    # Invert the cloth. The same initial water distribution should migrate
    # toward the new low edge without losing water or exceeding saturation.
    results = []
    for sign in (-1, 1):
        w.piece.p[:, 2] = 1.0 + sign * w.node_uv[:, 1] * w.span[1]
        w.water.fill(0.7 * w.capacity)
        for _ in range(100):
            w.wick([])
        np.testing.assert_allclose(w.water.mean(), 0.7 * w.capacity)
        assert w.water.max() <= w.capacity and w.water.min() >= 0
        results.append(np.average(np.arange(64), weights=w.water.sum(axis=1)))
    assert results[0] > 31.5 > results[1]
    print(
        "Crossings, saturation, counter shielding and downhill movement passed",
        flush=True,
    )


def trial(e, record=None):
    e.reset(seed=3, options={"mess": "busy", "layout": 18, "cloth": True})
    tea = e.tea
    w = tea.linens["towel"]
    towel = w.piece
    cup = tea.cups[1]
    d, m = e.d, e.m
    bid = m.body(cup.name).id
    start = d.xpos[bid].copy()
    aim = np.array([towel.p[:, 0].mean() + 0.128, 2.302, 1.131])
    ctrl = e.normalize(d.ctrl)
    for k in range(264):
        if k < 166:
            target = start + (aim - start) * (ease((k - 19) / 34) - ease((k - 99) / 34))
            target[2] = start[2] + (aim[2] - start[2]) * (
                ease(k / 22) - ease((k - 130) / 27)
            )
            angle = 0.76 * (ease((k - 60) / 16) - ease((k - 85) / 16))
            goal = np.array([-np.sin(angle), 0, np.cos(angle)])
            omega = d.cvel[bid, :3]
            acc = (
                112 * (target - d.xpos[bid])
                - 19 * d.joint("free_counter_cup").qvel[:3]
                + [0, 0, 9.81]
            )
            d.xfrc_applied[bid, :3] = m.body_mass[bid] * acc
            d.xfrc_applied[bid, 3:] = np.clip(
                0.34 * np.cross(d.xmat[bid].reshape(3, 3)[:, 2], goal) - 0.026 * omega,
                -0.19,
                0.19,
            )
        else:
            d.xfrc_applied[bid] = 0
        if k == 156:
            towel.grab = len(towel.p) // 2
            pivot = towel.p[towel.grab].copy()
        if towel.grab >= 0:
            lift = ease((k - 156) / 36) - ease((k - 205) / 28)
            towel.target[:] = pivot + [
                -0.049 * ease((k - 156) / 50),
                0.018 * lift,
                0.218 * lift,
            ]
            if k == 230:
                towel.grab = -1
        e.step(ctrl)
        balance(tea)
        assert not tea.cloth.active
        assert w.water.min() >= 0 and w.water.max() <= w.capacity * (1 + 1e-8)
        if w.active:
            np.testing.assert_allclose(
                towel.node_mass.sum(), 0.052 + w.water.sum() * 1000, atol=1e-7
            )
        if k == 154:
            assert w.active and tea.pools
        if k == 200:
            assert towel.p[:, 2].min() > 0.99
            lifted = w.water.sum()
        if k == 263:
            assert w.water.sum() > lifted + 1e-6
        if k in (58, 83, 98, 154, 200, 263):
            print(
                k,
                "spilled, retained, pools mL",
                np.round(
                    np.array(
                        [
                            cup.initial - cup.volume,
                            w.water.sum(),
                            sum(p[3] for p in tea.pools if p[2] == 0.94),
                            sum(p[3] for p in tea.pools if p[2] == 0),
                        ]
                    )
                    * 1e6,
                    3,
                ),
                "lowest",
                towel.p[:, 2].min(),
                flush=True,
            )
        if record and k % 2 == 0:
            record(k)
    assert not d.warning.number.any() and not tea.air
    assert w.water.sum() > 1e-5
    assert d.xmat[bid, 8] > 0.99
    e.reset(seed=3, options={"mess": "busy", "layout": 18, "cloth": True})
    assert towel.node_mass is None and not e.tea.linens["towel"].active


def film(e):
    p = Playback(e, "busy", 18)
    cam = p.camera
    cam.target = np.array([1.119, 2.295, 1.02])
    cam.eye = cam.target + [-0.226, -0.612, 0.332]
    cam.mm = 34
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1600, 900))
        out = ctx.simple_framebuffer((1280, 720))
        ff = encoder(out, "Kitchen-spill")

        def record(k):
            r.draw(cam, out)
            assert ctx.error == "GL_NO_ERROR"
            ff.stdin.write(out.read())
            if k in (0, 88, 148, 198, 262):
                snapshot(out, f"outputs/soak/frame-{k}.png")

        try:
            trial(e, record)
        finally:
            ff.stdin.close()
            status = ff.wait()
        assert status == 0
    finally:
        ctx.release()
        glfw.terminate()


def camera():
    import mujoco as mj
    from PIL import Image

    from vision import VisionApartment

    with VisionApartment(sensors=("head",)) as v:
        e = v.unwrapped

        def compare(k):
            if k != 198:
                return
            joints = [
                e.d.joint(name).qpos for name in ("head_yaw_joint", "head_pitch_joint")
            ]
            old = [q.copy() for q in joints]
            w = e.tea.linens["towel"]
            water, peak = w.water.copy(), w.peak.copy()
            try:
                joints[0][:] = 1.04
                joints[1][:] = 0
                mj.mj_forward(e.m, e.d)
                on = v.observation(None)["head"]
                w.water.fill(0)
                w.peak.fill(0)
                off = v.observation(None)["head"]
                changed = (np.abs(on.astype(float) - off).max(axis=2) > 8).sum()
                print("Head pixels changed by moisture", changed, flush=True)
                Image.fromarray(on).save("outputs/soak/head.png")
                assert changed > 10
            finally:
                w.water[:] = water
                w.peak[:] = peak
                for q, original in zip(joints, old, strict=True):
                    q[:] = original
                mj.mj_forward(e.m, e.d)

        trial(e, compare)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--movie", action="store_true")
    parser.add_argument("--camera", action="store_true")
    args = parser.parse_args()
    Path("outputs/soak").mkdir(parents=True, exist_ok=True)
    if args.camera:
        camera()
    if args.movie or not args.camera:
        with Apartment(look_at_table=True) as env:
            routing(env)
            if args.movie:
                film(env)
            else:
                trial(env)
