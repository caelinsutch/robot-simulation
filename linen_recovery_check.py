"""Compare an aged and unaged fold starting from the same released mesh."""

import sys
from copy import copy
from pathlib import Path

import glfw
import numpy as np

from drying import FLUX
from linen_crease_check import trial
from realtime import Apartment, Camera, Renderer, snapshot, window
from wicking import Wicking

OUT = Path("outputs/creases")


def half_wet(t):
    w = Wicking(t)
    w.water[: len(w.water) // 2] = 0.7 * w.capacity
    w.active = True
    w.update_load()
    return w


def isolated(t):
    # Two half-wet samples of the same crease. Check time subdivision
    # across the instant the last water leaves the wet half.
    def sample():
        a = copy(t)
        a.curvature = t.curvature.copy()
        a.recovering_bend = None
        return half_wet(a)

    whole = sample()
    split = sample()
    a = whole.piece
    original = a.curvature.copy()
    a.grab = 1
    a.relax(3600)
    np.testing.assert_array_equal(a.curvature, original)
    a.grab = -1
    a.sleep = np.zeros(1)
    water = whole.water.sum()
    lost = whole.dry(FLUX * 3600)
    assert a.sleep is None
    dry = sample()
    dry.piece.relax(3600)
    n = a.n
    np.testing.assert_allclose(a.curvature[-4:], dry.piece.curvature[-4:], atol=1e-8)
    assert np.max(abs(a.curvature[: n // 2] - dry.piece.curvature[: n // 2])) > 1e-5
    lost += whole.dry(FLUX * 3600 * 23)
    for _ in range(1440):
        split.dry(FLUX * 60)
    assert not whole.active and not split.active
    np.testing.assert_allclose(lost, water, atol=1e-16)
    np.testing.assert_allclose(
        a.recovering_bend, split.piece.recovering_bend, atol=1e-12
    )
    np.testing.assert_allclose(a.curvature, split.piece.curvature, atol=1.01e-5)
    whole.dry(FLUX * 3600 * 240)
    np.testing.assert_allclose(a.curvature, a.lasting_bend, atol=1.01e-5)
    assert abs(a.curvature - a.pressed).max() > 1e-4


def age(e, name, draw):
    trial(e, name)
    t = e.fabrics.items[name]
    isolated(t)
    w = e.tea.linens[name]
    # A short trail of tea across the raised folds. Redistribute it
    # through the weave while the supports remain fixed.
    center = np.array([0.46, 0.24] if name == "towel" else [0.69, 0.34])
    for delta in ((-0.09, -0.06), (-0.07, -0.03), (0, 0), (0.055, 0.035)):
        uv = center + delta
        remaining = w.take(np.array(uv), 1.6e-6)
        e.tea.cups[0].volume -= 1.6e-6 - remaining
    for _ in range(42):
        w.wick([])
    fixed = e.d.qpos.copy()
    pos = t.p.copy()
    original = t.curvature.copy()
    stain = w.peak.copy()
    if draw:
        draw(t, "damp")
    e.tea.dry(24 * 3600)
    np.testing.assert_array_equal(fixed, e.d.qpos)
    np.testing.assert_array_equal(pos, t.p)
    np.testing.assert_array_equal(stain, w.peak)
    assert not w.active and t.node_mass is None
    aged = t.curvature.copy()
    f = e.fabrics
    boxes, extent = f.bounds(e.d)
    boxes = boxes.copy()
    if name == "napkin":
        boxes[f.table, 2] -= t.skin - 0.0018
    # Both branches have identical dry mass, supports and initial velocity.
    previous = t.prev.copy()

    def settle(bend):
        t.curvature[:] = bend
        t.p[:] = pos
        t.prev[:] = previous
        t.sleep = None
        for _ in range(50):
            t.step(e.d, boxes, extent, f.body, f.planes)
        return t.p.copy()

    baseline = settle(original)
    if draw:
        draw(t, "unrelaxed")
    final = settle(aged)
    if draw:
        draw(t, "relaxed")
    difference = np.linalg.norm(final - baseline, axis=1)
    print(
        name,
        "maximum / RMS motion vs fixed folds mm",
        1000 * difference.max(),
        1000 * np.sqrt(np.mean(difference**2)),
        flush=True,
    )
    assert difference.max() > 0.0001 and np.isfinite(final).all()


def main(e, views):
    if views:
        OUT.mkdir(exist_ok=True, parents=True)
        _, ctx = window(False)
        r = Renderer(ctx, e, (1440, 900))
        out = ctx.simple_framebuffer(r.size)
        cam = Camera()

        def draw(t, label):
            if label == "damp":
                cam.target = (
                    np.array([0.72, -0.29, 0.754])
                    if t.name == "napkin"
                    else np.array([t.p[:, 0].mean(), 2.26, 0.945])
                )
                cam.eye = cam.target + [-0.22, -0.38, 0.19]
                cam.mm = 48
            r.draw(cam, out)
            assert ctx.error == "GL_NO_ERROR"
            snapshot(out, OUT / f"{t.name}-{label}.png")
            if label == "relaxed" and t.name == "napkin":
                head = Camera()
                head.sensor = "head"
                sensor = ctx.simple_framebuffer((640, 360))
                w = e.tea.linens[t.name]
                pigment = w.peak.copy()
                try:
                    r.draw(head, sensor)
                    snapshot(sensor, OUT / "head-dry.png")
                    stained = np.frombuffer(sensor.read(), np.uint8).astype(int)
                    w.peak.fill(0)
                    r.draw(head, sensor)
                    clean = np.frombuffer(sensor.read(), np.uint8)
                    changed = (
                        abs(stained - clean).reshape(-1, 3).max(axis=1) > 4
                    ).sum()
                    print("Head pixels changed by dry tea", changed, flush=True)
                    assert changed > 10
                finally:
                    w.peak[:] = pigment
                    sensor.release()
    else:
        draw = None
    try:
        for name in ("napkin", "towel"):
            age(e, name, draw)
    finally:
        if views:
            ctx.release()
            glfw.terminate()


if __name__ == "__main__":
    with Apartment(look_at_table=True) as e:
        main(e, "--views" in sys.argv)
