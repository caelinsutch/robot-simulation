"""Repeat a fabric pinch with fixed supports and inspect the released cloth."""

import sys
from pathlib import Path
from unittest.mock import patch

import glfw
import numpy as np

from grip_demo import encoder
from realtime import Apartment, Camera, Renderer, snapshot, window


def trial(e, name, control=False, draw=None):
    e.reset(seed=3, options={"mess": "busy", "layout": 18, "cloth": True})
    f = e.fabrics
    t = f.items[name]
    assert t.pressed is None
    initial = t.curvature.copy()
    b, extent = f.bounds(e.d)
    b = b.copy()
    if name == "napkin":
        b[f.table, 2] -= t.skin - 0.0018
    for j in range(215):
        if j == 25:
            t.grab = t.n // 2 * t.n + (0 if name == "napkin" else t.n // 2)
            start = t.p[t.grab].copy()
        if j == 155:
            t.grab = -1
            saved = t.curvature.copy()
        if t.grab >= 0:
            u = np.clip((j - 25) / 53, 0, 1)
            delta = (
                [0.105 * u, 0, 0.052 * np.sin(np.pi * u) + 0.009 * u]
                if name == "napkin"
                else [0.045 * u, 0, 0.062 * u]
            )
            t.target[:] = start + delta
        t.step(e.d, b, extent, f.body, f.planes)
        if draw and j % 2 == 0:
            draw(j, t)
    print(
        name,
        control,
        "peak set (mm)",
        1000 * abs(saved - initial).max(),
        "max z",
        t.p[:, 2].max(),
        flush=True,
    )
    if not control:
        np.testing.assert_array_equal(t.curvature, saved)
        assert abs(saved - initial).max() > 0.0004
    return t.p.copy()


def response(e, name):
    # Impose precisely the same V fold at two water loads. No gravity
    # or slip here, so only the local material response can differ.
    amounts = []
    for wet in (False, True):
        e.reset(seed=3, options={"mess": "busy", "layout": 18, "cloth": True})
        t = e.fabrics.items[name]
        initial = t.curvature.copy()
        w = e.tea.linens[name]
        if wet:
            w.water.fill(0.65 * w.capacity)
            w.update_load()
        t.p[:] = t.rest - t.rest.mean(0)
        t.grab = 0
        t.crease_step()
        t.p[:] = t.p[:, [1, 2, 0]] + [0.12, 0.22, 0.45]
        for _ in range(35):
            t.crease_step()
        np.testing.assert_array_equal(t.curvature, initial)
        x = t.p[:, 2] - 0.45
        t.p[:, 2] = 0.45 + 0.6 * x
        t.p[:, 1] = 0.22 + 0.8 * abs(x)
        t.crease_step()
        np.testing.assert_array_equal(t.curvature, initial)
        for _ in range(38):
            t.crease_step()
        change = abs(t.curvature - initial)
        assert change[:, :, 1].max() == 0
        assert np.count_nonzero(change) == t.n
        amounts.append(change[t.n // 2, t.n // 2, 0])
        for _ in range(190):
            t.crease_step()
        assert (
            abs(t.curvature) <= np.maximum(abs(initial), 0.54 * t.pitch) + 1e-7
        ).all()
        after = t.curvature.copy()
        t.grab = -1
        t.crease_step()
        np.testing.assert_array_equal(t.curvature, after)
        # A second pinch held flat can press out this crease. Neither the
        # original layout nor unaffected neighbouring yarns should drift.
        t.grab = 0
        t.crease_step()
        t.p[:, 1] = 0.22
        t.p[:, 2] = 0.45 + x
        for _ in range(100):
            t.crease_step()
        affected = change > 0
        assert abs(t.curvature[affected]).max() < 0.35 * abs(after[affected]).max()
        np.testing.assert_array_equal(t.curvature[change == 0], initial[change == 0])
    print(
        name, "dry and damp crease response (mm)", np.array(amounts) * 1000, flush=True
    )
    assert amounts[1] > 1.4 * amounts[0] > 0


def main(e, render, movie):
    ff = None
    if render:
        folder = Path("outputs/creases")
        folder.mkdir(exist_ok=True, parents=True)
        _, ctx = window(False)
        r = Renderer(ctx, e, (1280, 800))
        out = ctx.simple_framebuffer(r.size)
        if movie:
            ff = encoder(out, "Linen-folds")
    try:
        for name in ("napkin", "towel"):

            def draw(j, t, reference=False):
                if j == 0:
                    draw.center = float(t.p[:, 0].mean())
                if reference and j != 214:
                    return
                still = j in (24, 54, 150, 214)
                if not still and not movie:
                    return
                cam = Camera()
                cam.target = (
                    np.array([0.712, -0.29, 0.758])
                    if t.name == "napkin"
                    else np.array([draw.center, 2.26, 0.942])
                )
                cam.eye = cam.target + [-0.24, -0.39, 0.235]
                cam.mm = 44
                r.draw(cam, out)
                assert ctx.error == "GL_NO_ERROR"
                if still:
                    suffix = "elastic" if reference else str(j)
                    snapshot(out, folder / f"{t.name}-{suffix}.png")
                if ff and not reference:
                    ff.stdin.write(out.read())

            with patch.object(e.fabrics.items[name], "crease_step", lambda: None):
                ref = trial(
                    e, name, True, (lambda j, t: draw(j, t, True)) if render else None
                )
            live = trial(e, name, False, draw if render else None)
            assert abs((ref - live)[:, 2]).max() > 0.0005
            response(e, name)
            print(
                "Peak height change mm",
                1000 * abs((ref - live)[:, 2]).max(),
                flush=True,
            )
    finally:
        if render:
            if ff:
                ff.stdin.close()
                assert ff.wait() == 0
            ctx.release()
            glfw.terminate()


if __name__ == "__main__":
    with Apartment(look_at_table=True) as e:
        main(e, "--render" in sys.argv or "--movie" in sys.argv, "--movie" in sys.argv)
