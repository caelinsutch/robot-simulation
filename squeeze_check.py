"""Exercise wet linen compression with actuator-driven jaws and staged saturation."""

import sys
from pathlib import Path

import glfw
import numpy as np

from faucet_check import verify
from grip_demo import encoder
from realtime import Apartment, Camera, Playback, Renderer, snapshot, window
from wicking import GRID


def check(e, movie=False):
    p = Playback(e)
    p.on_key(None, glfw.KEY_G, 0, glfw.PRESS, 0)
    tea = e.tea
    cloth = tea.cloth
    piece = cloth.piece
    pinch = tea.pinch
    start = None
    hits = 0
    if movie:
        _, ctx = window(False)
        r = Renderer(ctx, e, (1120, 840))
        out = ctx.simple_framebuffer(r.size)
        cam = Camera()
        overview = Camera()
        pair = ctx.simple_framebuffer((2 * r.size[0], r.size[1]))
        ff = encoder(pair, "Squeeze-" + e.robot)
        # Lift only the shadow camera, using a highlight-preserving exposure curve.
        x = np.arange(256) / 255
        tone = np.rint(255 * (5 * x**2.2 / (1 + 4 * x**2.2)) ** (1 / 2.2)).astype(
            np.uint8
        )

        def rgb():
            return np.frombuffer(out.read(), np.uint8).reshape(r.size[1], r.size[0], 3)

    try:
        for j in range(590):
            p.step()
            if start is None:
                assert not tea.expressed.any()
                if pinch.piece is not piece or piece.p[piece.grab, 2] < (
                    0.901 if e.robot == "so101" else 0.83
                ):
                    continue
                start = j
                # Stage a freshly saturated patch during a real grasp. Take
                # tea from the cup and charge the rinse to the supply.
                ids, weights = piece.patch
                center = weights @ cloth.node_uv[ids]
                radius = np.linalg.norm((GRID - center) * cloth.span, axis=2)
                cloth.water[:] = cloth.capacity * np.clip(
                    (0.026 - radius) / 0.007, 0, 1
                )
                cloth.rinse[:] = 0.3 * cloth.water
                cloth.active = True
                cloth.update_load()
                tea.cups[0].volume -= 0.7 * cloth.water.sum()
                tea.tap.emitted = tea.tap.absorbed = cloth.rinse.sum()
                point = weights @ piece.p[ids]
                print(
                    e.robot,
                    j,
                    "staged mL",
                    1e6 * cloth.water.sum(),
                    "point",
                    point,
                    flush=True,
                )
            verify(e)
            assert cloth.water.min() >= 0 and cloth.water.max() <= cloth.capacity * (
                1 + 1e-10
            )
            assert np.all(cloth.rinse <= cloth.water + 1e-18)
            np.testing.assert_allclose(
                piece.mass, piece.dry_mass + cloth.water.sum() * 1000
            )
            if tea.air:
                hits += 1
                assert np.isfinite(tea.mesh()).all()
            if j - start in (2, 5, 9, 16, 29, 54):
                print(
                    j - start,
                    "air",
                    len(tea.air),
                    "deposited µL",
                    sum(p[3] for p in tea.pools + tea.clear_pools) * 1e9,
                    "low",
                    piece.p[:, 2].min(),
                    flush=True,
                )
            if movie and j - start <= 42:
                cam.target = point + [0.001, 0.003, -0.058]
                cam.eye = point + [-0.028, -0.019, -0.145]
                if e.robot != "so101":
                    cam.eye = point + [-0.03, -0.019, -0.083]
                    cam.target = point + [0.006, 0.006, -0.015]
                cam.mm = 15
                r.draw(cam, out)
                assert ctx.error == "GL_NO_ERROR"
                macro = tone[rgb()]
                if j - start in (2, 5, 9, 16, 29):
                    snapshot(out, Path(f"outputs/squeeze/{e.robot}-{j - start}.png"))
                overview.target = point + [0.01, 0.0, -0.012]
                overview.eye = overview.target + [-0.316, -0.307, 0.08]
                overview.mm = 39
                r.draw(overview, out, reuse_shadows=True)
                assert ctx.error == "GL_NO_ERROR"
                ff.stdin.write(np.concatenate([rgb(), macro], axis=1).tobytes())
            if j - start >= 55:
                break
        print(
            e.robot, "emitted µL", tea.expressed * 1e9, "air frames", hits, flush=True
        )
        assert hits and tea.expressed.min() > 0 and not pinch.slip
        assert not e.d.warning.number.any()
    finally:
        if movie:
            ff.stdin.close()
            assert ff.wait() == 0
            ctx.release()
            glfw.terminate()


def fixture(e):
    """Prescribe tip positions to isolate uptake and discharge above a bare table."""
    e.reset(seed=3, options={"cloth": True, "mess": "busy", "layout": 18})
    t, d = e.tea, e.d
    grip = t.pinch
    grip.hand = 0
    ids = grip.tips[0]
    for cloth in t.linens.values():
        p = grip.piece = cloth.piece
        uv = p.rest[:, :2] - p.rest[:, :2].mean(0)
        p.p[:] = np.column_stack((uv, np.zeros(len(uv)))) + [0.745, -0.274, 0.91]
        p.prev[:] = p.p
        center = p.p.mean(0)
        mask = np.linalg.norm((GRID - 0.5) * cloth.span, axis=2) < 0.014
        cloth.water[mask] = cloth.capacity
        cloth.rinse[mask] = cloth.capacity * 0.25
        t.tap.emitted += cloth.rinse.sum()
        t.tap.absorbed += cloth.rinse.sum()
        t.cups[0].volume -= cloth.water.sum() * 0.75
        cloth.active = True
        for gap in (0.018, 0.002):
            d.geom_xpos[ids] = center + np.array(
                [[0.0, 0.0, -gap / 2], [0.0, 0.0, gap / 2]]
            )
            before = t.expressed.copy()
            cloth.squeeze(t, d)
            if gap > 0.01:
                np.testing.assert_array_equal(before, t.expressed)
            else:
                assert np.all(t.expressed > before)
        grip.piece = None
        print(
            "Prescribed",
            p.name,
            "released µL",
            (t.expressed - before) * 1.0e9,
            flush=True,
        )
        for _ in range(14):
            t.step(d)
            verify(e)
        assert not t.air
        # Move the first sheet out of the way for the towel.
        p.p[:, 1] += 1.0
        p.prev[:] = p.p
    assert t.pools and t.clear_pools
    assert all(p[2] == 0.74 for p in t.pools + t.clear_pools)
    print("Separate tea and water deposits verified.", flush=True)


if __name__ == "__main__":
    Path("outputs/squeeze").mkdir(exist_ok=True, parents=True)
    with Apartment(look_at_table=True, robot=sys.argv[1]) as env:
        if env.robot == "taku":
            fixture(env)
        check(env, "--movie" in sys.argv)
