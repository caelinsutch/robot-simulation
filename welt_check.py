"""Replay recorded soft contacts and inspect the seam in matched views."""

from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from realtime import Apartment, Camera, Renderer, snapshot, window

ROOT = Path("outputs/welt")
ROOT.mkdir(exist_ok=True, parents=True)


def contact(piece):
    """Press two isolated nodes against a level box using the live solver."""
    ring = piece.ids[piece.welt.path[::2]]
    assert len(np.unique(ring)) == 96
    panel = piece.ids[len(piece.ids) // 4]
    gap = piece.clearance[[panel, ring[0]]].copy()
    np.testing.assert_allclose(gap, [piece.skin, piece.welt.projection])
    assert np.count_nonzero(piece.clearance > piece.skin) == len(ring)
    start = np.array([[0.12, 0, 0.1], [-0.12, 0, 0.1]], "f")
    now, prev = start.copy(), start.copy()
    box = np.array([0, 0, 0, 0.4, 0.4, 0.1, *np.eye(3).ravel(), 0, 0], "f")
    reaction = np.zeros(3, "f")
    piece.lib.solve(
        2,
        now.ctypes.data,
        prev.ctypes.data,
        0,
        None,
        1,
        box.ctypes.data,
        start.ctypes.data,
        -1,
        None,
        piece.skin,
        0,
        None,
        reaction.ctypes.data,
        0,
        None,
        None,
        0,
        None,
        None,
        None,
        0,
        None,
        gap.ctypes.data,
        None,
        None,
        None,
    )
    np.testing.assert_allclose(now[:, 2] - 0.1, gap, atol=1.0e-7)


def validate(piece):
    from cover_strain import CoverStrain
    from welt import SIDES

    contact(piece)
    v = piece.draw()
    welt = piece.welt
    f = piece.faces[piece.faces[:, 0] >= welt.start]
    assert len(f) == 2 * len(welt.path) * SIDES
    a, b, c = v[f, :3].transpose(1, 0, 2)
    area = np.cross(b - a, c - a)
    assert (np.sum(area * v[f, 3:6].mean(1), axis=1) > 0).all()
    edges = np.sort(f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    assert (np.unique(edges, axis=0, return_counts=True)[1] == 2).all()
    trim = v[welt.start :]
    assert np.isfinite(trim).all()
    np.testing.assert_allclose(np.linalg.norm(trim[:, 3:6], axis=1), 1.0, atol=1e-5)
    assert (
        np.linalg.norm(trim[:, :3] - v[welt.source, :3], axis=1).max()
        <= welt.radius * 1.261
    )
    field = CoverStrain(piece)
    np.testing.assert_allclose(field.sample(piece.rest * 0.9), 0.1, atol=2e-5)
    assert np.isfinite(field.sample(piece.p)).all()


def views(e, small, label):
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1440, 960))
        out = ctx.simple_framebuffer(r.size)
        cam = Camera()
        for t in [100, 194, 274, 360, 480] if small else [0, 54, 138]:
            name = "pillow3" if small else "pillow0"
            piece = e.fabrics.items[name]
            with np.load(ROOT / f"{name}-{t}.npz") as pose:
                e.d.qpos[:] = pose["q"]
                for k, p in e.fabrics.items.items():
                    p.p[:] = pose[k]
            mj.mj_forward(e.m, e.d)
            for item in e.fabrics.items.values():
                if item.body:
                    validate(item)

            def frame(tag, eye, aim, mm, sensor=None):
                cam.eye = np.array(eye)
                cam.target = np.array(aim)
                cam.mm = mm
                cam.sensor = sensor
                r.draw(cam, out)
                assert ctx.error == "GL_NO_ERROR"
                snapshot(out, ROOT / f"{label}-{tag}.png")

            if small:
                center = piece.p.mean(0)
                frame(f"grip-{t}", center + [0.25, -0.28, 0.10], center, 53)
                if t == 360:
                    frame("wrist", center, center, 50, "wrist")
            else:
                frame(f"sofa-{t}", [-2.03, -2.09, 1.13], [-2.68, -1.33, 0.75], 42)
                if t == 0:
                    frame("detail", [-2.45, -1.86, 1.06], [-2.701, -1.54, 0.84], 62)
            print(name, t, flush=True)
    finally:
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    for small in (False, True):
        with Apartment(
            robot="piper" if small else "taku",
            look_at_table=True,
            bench_pillow=small,
            flat=small,
        ) as e:
            import crease_check
            from realtime import Playback

            crease_check.ROOT = ROOT
            crease_check.frames(e, Playback(e), small)
            views(e, small, "sewn")
