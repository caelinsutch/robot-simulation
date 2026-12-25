"""Exercise a real tilted cup and check conservation through edge discharge."""

import argparse
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from grip_demo import encoder
from realtime import Apartment, Camera, Playback, Renderer, snapshot, window
from runoff import FILM
from tea import MAX_POOLS, Tea
from tea_check import balance

OUT = Path("outputs/runoff")


def amounts(tea):
    return (
        np.array(
            [
                sum(p[3] for p in tea.pools if p[2] > 0),
                sum(p[2] for p in tea.air),
                sum(p[3] for p in tea.pools if p[2] == 0),
            ]
        )
        * 1e6
    )


def boundaries(e):
    """Discharge cannot begin until the wet front touches an open rim."""
    e.reset(seed=3)
    cases = [
        ((0.614, -0.535, 0.74), 0.074, {(0, -1)}),
        ((1.246, 0.15, 0.74), 0.034, {(0, 1)}),
        ((1.0, 0.74, 0.74), 0.04, {(1, 1)}),
        ((0.545, -0.766, 0.74), 0.005, {(0, -1), (1, -1)}),
        ((1.1, 2.234, 0.94), 0.014, {(1, -1)}),
        ((0.708, -0.535, 0.74), None, set()),
        ((0.62, 2.82, 0.94), None, set()),
    ]
    for xyz, distance, expected in cases:
        tea = Tea(e.d)
        amount = 149e-6
        tea.cups[0].volume -= amount
        tea.deposit(np.array(xyz), amount)
        edges = set()
        spray = False
        for tick in range(350):
            tea.step(e.d, evaporation=False)
            balance(tea)
            edges.update((key[1], key[3]) for key in tea.lips)
            spray |= any(p[3] == "spray" for p in tea.air)
            assert len(tea.pools) <= MAX_POOLS
            assert all(p[3] > 0 and p[4] > 0 for p in tea.pools)
            if tick in (0, 25, 90, 270):
                mesh = tea.mesh()
                assert (
                    mesh.shape[1] == 8
                    and len(mesh) % 3 == 0
                    and np.isfinite(mesh).all()
                )
            if xyz == cases[0][0] and tick < 4:
                assert not tea.air
        retained = amount if distance is None else FILM * np.pi * distance**2
        np.testing.assert_allclose(
            amounts(tea), [retained * 1e6, 0, (amount - retained) * 1e6], atol=1e-6
        )
        assert edges == expected and not tea.drained and not tea.air
        if expected:
            assert spray and tea.streaks
        print("Checked", xyz, "floor mL", round(amounts(tea)[2], 2), flush=True)


def trial(e, r=None, movie=False):
    p = Playback(e)
    d = e.d
    # The same bounded translation and torque as Shift-Option-drag.
    d.joint("free_cup").qpos[:2] = [0.735, -0.535]
    mj.mj_forward(e.m, d)
    e.tea = Tea(d)
    tea = e.tea
    p.hold = e.normalize(d.ctrl)
    p.manual = p.squeeze = True
    bid = e.m.body("cup").id
    p.grab = bid, d.xpos[bid].copy(), (0, 0), np.zeros((3, 2))
    if r:
        out = r.ctx.simple_framebuffer((1280, 720))
        c = Camera()
        cam = Camera()
        cam.sensor = "head"
        sensor = r.ctx.simple_framebuffer((640, 360))
    ff = encoder(out, "Runoff") if movie else None
    try:
        for k in range(300):
            p.cursor = (
                -np.clip((k - 33) * 4, 0, 114) + np.clip((k - 82) * 4, 0, 114),
                -np.clip((k - 6) * 6, 0, 144) + np.clip((k - 112) * 5, 0, 144),
            )
            if k == 158:
                p.grab = None
            p.step()
            balance(tea)
            still = k in (68, 86, 116, 168, 210, 282)
            if still:
                print(k, amounts(tea), len(tea.air), flush=True)
            if r and k % 2 == 0 and (still or ff):
                if k < 96:
                    c.eye = np.array([0.24, -0.942, 1.115])
                    c.target = np.array([0.637, -0.528, 0.799])
                    c.mm = 37
                elif k < 158:
                    c.eye = np.array([0.164, -0.824, 0.677])
                    c.target = np.array([0.532, -0.534, 0.666])
                    c.mm = 40
                else:
                    c.eye = np.array([0.133, -1.015, 0.296])
                    c.target = np.array([0.517, -0.52, 0.072])
                    c.mm = 42
                r.draw(c, out)
                if ff:
                    ff.stdin.write(out.read())
                if still:
                    snapshot(out, OUT / f"spill-{k}.png")
                if k == 86:
                    r.draw(cam, sensor, reuse_shadows=True)
                    snapshot(sensor, OUT / "head.png")
                    before = np.frombuffer(sensor.read(), np.uint8).astype(int)
                    # With the same pose, visibility and cup stream, hide only
                    # the falling runoff. Its pixels must reach the head view.
                    original = tea.air
                    try:
                        tea.air = [q for q in original if isinstance(q[3], str)]
                        r.draw(cam, sensor, reuse_shadows=True)
                        delta = np.abs(before - np.frombuffer(sensor.read(), np.uint8))
                        count = np.count_nonzero(delta.reshape(-1, 3).max(1) > 4)
                        assert count > 20
                        print("Head pixels changed by runoff", count, flush=True)
                    finally:
                        tea.air = original
                assert r.ctx.error == "GL_NO_ERROR"
    finally:
        if ff:
            ff.stdin.close()
            assert ff.wait() == 0
    above, air, floor = amounts(tea)
    assert above > 10 and floor > 50 and air == 0
    assert not d.warning.number.any() and d.xmat[bid, 8] > 0.99
    p.reset()
    assert not e.tea.streaks and not e.tea.air and not e.tea.pools
    assert not e.tea.ripples.any() and not e.tea.lips
    balance(e.tea)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--views", action="store_true")
    parser.add_argument("--movie", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with Apartment(look_at_table=True) as env:
        boundaries(env)
        if args.views or args.movie:
            _, ctx = window(False)
            try:
                trial(env, Renderer(ctx, env, (1600, 900)), args.movie)
            finally:
                ctx.release()
                glfw.terminate()
        else:
            trial(env)
