"""Pour, lift, release and reset using the live Shift-G interaction."""

import argparse
from pathlib import Path

import glfw
import numpy as np

from arms import MODELS
from grip_demo import encoder
from realtime import Apartment, Camera, Playback, Renderer, snapshot, window
from tea_check import balance


def verify_wicking(env):
    env.reset(seed=3, options={"cloth": True})
    cloth = env.tea.cloth
    a = cloth.piece
    # A short airborne segment misses the fabric. Reversing a segment
    # across a turned-over piece still finds the same material point.
    node = a.tri[114]
    hit = a.p[node].mean(0)
    delta = np.array([0.0, 0.0, 0.025])
    assert cloth.absorb(hit + 2 * delta, hit + delta, 1e-6) == (1e-6, None)
    rest, point = cloth.absorb(hit + delta, hit - delta, 1e-6)
    assert point is not None
    initial = cloth.water.copy()
    np.testing.assert_allclose(rest + initial.sum(), 1e-6)
    cloth.water.fill(0)
    a.p[:, :2] *= -1
    moved = hit * np.array([-1, -1, 1])
    cloth.absorb(moved - delta, moved + delta, 1e-6)
    np.testing.assert_allclose(initial, cloth.water, atol=1e-13)
    # No wicking across air. Lowering the cloth transfers water to the
    # fibres, then the damp region continues spreading without a source.
    a.p[:, :2] *= -1
    pools = [np.r_[hit[:2], 0.74, 8e-6, 0.023]]
    a.p[:, 2] += 0.02
    cloth.wick(pools)
    assert pools[0][3] == 8e-6
    a.p[:, 2] = 0.74 + a.skin
    cloth.wick(pools)
    assert pools[0][3] < 8e-6
    before = cloth.water.sum()
    np.testing.assert_allclose(before + pools[0][3], initial.sum() + 8e-6)
    maximum = cloth.water.max()
    for _ in range(100):
        cloth.wick([])
    np.testing.assert_allclose(cloth.water.sum(), before)
    assert cloth.water.max() < maximum
    cloth.water.fill(cloth.capacity)
    remaining, _ = cloth.absorb(hit + delta, hit - delta, 1e-6)
    assert remaining == 1e-6


def test(env, views=False, level="slight", layout=7):
    p = Playback(env, level, layout)
    p.on_key(None, glfw.KEY_G, 0, glfw.PRESS, glfw.MOD_SHIFT)
    a = env.fabrics.items["napkin"]
    tea = env.tea
    cloth = tea.cloth
    assert p.wet and a.mass == a.dry_mass and not cloth.active
    small = env.robot != "taku"
    lift = 400 if small else 510
    if views:
        _, ctx = window(False)
        r = Renderer(ctx, env, (1600, 900))
        out = ctx.simple_framebuffer((1280, 720))
        cam = Camera()
        x, y, _ = a.p.mean(0)
        cam.eye = np.array([x - 0.36, y - 0.405, 1.106])
        cam.target = np.array([x, y - 0.021, 0.806])
        cam.mm = 41
        ff = encoder(out, "Wicking-" + env.robot)
    loads = []
    try:
        for k in range(750):
            p.step()
            balance(tea)
            if k == 120:
                assert cloth.water.sum() > 1e-6 and tea.pools
            if cloth.active:
                np.testing.assert_allclose(
                    a.node_mass.sum(), a.dry_mass + 1000 * cloth.water.sum(), atol=1e-7
                )
                assert (
                    cloth.water.max() <= cloth.capacity * (1 + 1e-8)
                    and cloth.water.min() >= 0
                )
            if p.info["pinch"] and a.p[:, 2].min() > 0.748:
                loads.append(p.info["load"])
            if views and k % 2 == 0 and (k <= 166 or k >= (300 if small else 398)):
                r.draw(cam, out)
                ff.stdin.write(out.read())
                if k in (80, 134, lift, lift + 56, 636 if small else 730):
                    snapshot(out, f"outputs/Wick-{env.robot}-{k}.png")
                    if k == lift:
                        cam.sensor = "wrist"
                        r.draw(cam, out, reuse_shadows=True)
                        snapshot(out, f"outputs/Wick-{env.robot}-wrist.png")
                        cam.sensor = None
                assert ctx.error == "GL_NO_ERROR"
            if p.finished:
                break
    finally:
        if views:
            ff.stdin.close()
            status = ff.wait()
            ctx.release()
            glfw.terminate()
            assert status == 0
    print(
        env.robot,
        k,
        round(a.mass * 1000, 2),
        "g",
        len(loads),
        "suspended ticks",
        p.info,
        flush=True,
    )
    assert p.info["success"] and not p.info["slip"] and len(loads) > 10
    assert not env.d.warning.number.any() and not tea.air
    p.reset(cloth=True)
    assert a.mass == 0.035 and a.node_mass is None and not env.tea.cloth.water.any()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--views", action="store_true")
    parser.add_argument("--robot", choices=MODELS)
    args = parser.parse_args()
    Path("outputs").mkdir(exist_ok=True)
    for robot in [args.robot] if args.robot else MODELS:
        with Apartment(look_at_table=True, robot=robot) as e:
            verify_wicking(e)
            test(e, args.views)
