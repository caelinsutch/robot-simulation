"""Compare the same tabletop in side light, close up and from Taku's head."""

import argparse
from pathlib import Path

import glfw
import numpy as np

from realtime import Apartment, Camera, Renderer, snapshot, window


def check_stock():
    from itertools import islice, pairwise

    from timber import boards

    pieces = list(islice(boards(), 5))
    triangles = np.concatenate(pieces)[:, :3].reshape(-1, 3, 3)
    # Each physical edge belongs to two faces, including glued boundaries
    # where duplicated UV vertices must meet without internal walls.
    edges = np.stack([triangles, np.roll(triangles, 1, axis=1)], axis=2)
    _, ids = np.unique(edges.round(7).reshape(-1, 3), axis=0, return_inverse=True)
    _, counts = np.unique(
        np.sort(ids.reshape(-1, 2), axis=1), axis=0, return_counts=True
    )
    assert (counts == 2).all()
    for left, right in pairwise(pieces):
        join = left[:, 0].max()
        np.testing.assert_allclose(join, right[:, 0].min(), atol=1e-8)
        for panel in (left, right):
            top = panel[
                (abs(panel[:, 0] - join) < 1e-8) & (abs(panel[:, 2] - 0.74) < 1e-8)
            ]
            assert top[:, 1].min() < -0.775 and top[:, 1].max() > 0.775


def views(e, label, mess, layout):
    root = Path("outputs/timber")
    root.mkdir(parents=True, exist_ok=True)
    e.reset(seed=3, options={"mess": mess, "layout": layout, "cloth": True})
    action = e.normalize(e.d.ctrl)
    for _ in range(24):
        e.step(action)
    _, ctx = window(False)
    try:
        renderer = Renderer(ctx, e, (1440, 960))
        out = ctx.simple_framebuffer(renderer.size)
        mark = (
            np.r_[e.marks[0, :2], 0.74]
            if e.marks[0, 3]
            else np.array([0.85, -0.5, 0.74])
        )
        counter = (
            np.r_[e.marks[2, :2], 0.94]
            if e.marks[2, 3]
            else np.array([0.86, 2.33, 0.94])
        )
        for name, eye, aim, mm in [
            ("counter", counter + [0.068, -0.255, 0.259], counter, 46),
            ("residue", mark + [-0.22, -0.145, 0.248], mark + [0.014, 0, 0.013], 46),
            ("wide", (-0.19, -0.85, 1.94), (0.91, 0, 0.74), 27),
            ("figure", (0.66, -0.712, 1.02), (0.872, -0.449, 0.74), 51),
            ("detail", (0.806, -0.54, 0.87), (0.872, -0.449, 0.74), 68),
            ("edge", (0.49, -0.4, 0.86), (0.616, -0.233, 0.74), 54),
            ("head", None, None, 0),
        ]:
            c = Camera()
            if eye is None:
                c.sensor = "head"
            else:
                c.eye, c.target, c.mm = np.array(eye), np.array(aim), mm
            renderer.draw(c, out)
            snapshot(out, root / f"{label}-{name}.png")
            assert ctx.error == "GL_NO_ERROR"
            idx = {"residue": 0, "counter": 2}.get(name)
            if idx is not None and e.marks[idx, 3]:
                # Isolate the shader response from motion and moisture transfer.
                # A fully cleaned patch should match a missing initial mark.
                def pixels():
                    return np.frombuffer(out.read(), np.uint8).reshape(-1, 3)

                original = pixels().astype(float)
                mask = e.tea.feet.clean[idx]
                saved, radius = mask.copy(), e.marks[idx, 2]
                try:
                    mask.fill(0)
                    renderer.draw(c, out)
                    clean_name = "clean" if idx == 0 else "counter-clean"
                    snapshot(out, root / f"{label}-{clean_name}.png")
                    cleaned = pixels().astype(float)
                    mask[:] = saved
                    # Disable only this ring. Strength also drives mug wear.
                    e.marks[idx, 2] = 0
                    renderer.draw(c, out)
                    reference = pixels()
                    changed = np.max(abs(original - cleaned), axis=1) > 3
                    print(name, changed.sum(), "changed pixels", flush=True)
                    assert changed.sum() > 100
                    assert np.max(abs(cleaned - reference)) <= 1
                    assert ctx.error == "GL_NO_ERROR"
                finally:
                    mask[:] = saved
                    e.marks[idx, 2] = radius
    finally:
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", nargs="?", default="busy")
    parser.add_argument("--mess", choices=("tidy", "slight", "busy"), default="busy")
    parser.add_argument("--layout", type=int, default=18)
    args = parser.parse_args()
    check_stock()
    with Apartment(look_at_table=True) as e:
        views(e, args.label, args.mess, args.layout)
