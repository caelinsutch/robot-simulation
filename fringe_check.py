"""Compare the live throw binding at room scale and near the rug."""

import sys
from pathlib import Path

import glfw
import numpy as np

from realtime import Apartment, Camera, Renderer, snapshot, window


def rug_shadow(r):
    _, y, width, height = r.rug_viewport
    depth = np.frombuffer(r.drape_depth.read(), "f").reshape(-1, width)
    return depth[y : y + height] < 1


def views(e, tag):
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1440, 960))
        out = ctx.simple_framebuffer(r.size)
        cam = Camera()
        for level, seed in [("tidy", 3), ("busy", 18), ("busy", 31)]:
            e.reset(seed=3, options={"mess": level, "layout": seed})
            inspect(e.fabrics.items["throw"])
            for key, eye, target, mm in [
                ("hem", [-1.775, -0.828, 0.231], [-2.19, -0.49, 0.092], 44),
                ("sofa", [-0.23, -1.187, 1.05], [-2.65, -0.32, 0.51], 26),
                ("wool", [-1.91, -0.521, 0.465], [-2.21, -0.445, 0.311], 47),
            ]:
                cam.eye = np.array(eye)
                cam.target = np.array(target)
                cam.mm = mm
                r.draw(cam, out)
                assert ctx.error == "GL_NO_ERROR"
                snapshot(out, Path(f"outputs/fringe/{tag}-{key}-{seed}.png"))
            mask = rug_shadow(r)
            print("rug shadow texels", seed, mask.sum(), flush=True)
            if seed == 18:
                assert mask.sum() > 1000
                busy = mask
            if seed == 31:
                assert (busy & ~mask).sum() > 1000
    finally:
        ctx.release()
        glfw.terminate()


def inspect(t):
    from throw_fringe import support

    f = t.fringe
    a = t.draw()
    assert np.isfinite(a).all()
    knots = f.p[:, 0]
    w = t.n * 2 - 1
    # Knots sit on the centreline of the two visible layers.
    top, bottom = a[: 2 * w * w, :3].reshape(2, w, w, 3)
    gap = np.linalg.norm(top - bottom, axis=2)
    np.testing.assert_allclose(gap, 2 * t.depth[: w * w].reshape(w, w), atol=5e-7)
    hem = ((top + bottom) * 0.5)[:, -1]
    shell = t.faces[t.faces[:, 0] < f.start]
    assert shell.max() < f.start
    edges = np.sort(
        np.stack([shell, np.roll(shell, -1, axis=1)], axis=-1).reshape(-1, 2), axis=1
    )
    assert (np.unique(edges, axis=0, return_counts=True)[1] == 2).all()
    np.testing.assert_allclose(knots, (hem[:-1] + hem[1:]) / 2, atol=5e-7)
    lengths = np.linalg.norm(np.diff(f.p, axis=1), axis=2)
    assert np.max(abs(lengths - f.length / (f.rings - 1))) < 1e-6
    v = a[f.start :, :3]
    assert np.min(v[:, 2] - support(v)) >= 0
    return knots


def surfaces():
    """Check both visible layers and the turned edge in all saved folds."""
    from types import SimpleNamespace

    from folds import crossings
    from lounging import drapes, sofa_model
    from textiles import Textile, library

    t = Textile(library(), None, "throw", sofa_model())
    shell = t.faces[t.faces[:, 0] < t.fringe.start]
    for bank in drapes():
        for i, pose in enumerate(bank):
            t.p[:] = pose
            t.fringe.reset(t.p)
            inspect(t)
            closed = SimpleNamespace(p=t.vbo[: t.fringe.start, :3], tri=shell)
            hits = crossings(closed)
            assert not hits, (len(bank), i, hits)
        print(len(bank), "closed throws passed", flush=True)


def lift(e, record):
    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    t = e.fabrics.items["throw"]
    k = t.n // 2
    node = (k + 1) * t.n - 1
    a = t.p[node].copy()
    f = t.fringe
    ctrl = e.normalize(e.d.ctrl)
    motion = []
    for i in range(122):
        if i < 56:
            t.grab = node
            amount = 0.5 - 0.5 * np.cos(np.pi * min(1.0, i / 41))
            t.target[:] = a + np.array([0.183, 0.077, 0.235]) * amount
        else:
            t.grab = -1
        e.step(ctrl)
        inspect(t)
        motion.append(f.p.copy())
        if record and i % 2 == 0:
            record(i)
    motion = np.array(motion)
    print("lift and rest m", motion[[0, 52, -1], 2 * k, 0, 2], flush=True)
    assert motion[52, 2 * k, 0, 2] > a[2] + 0.15
    assert motion[-1, 2 * k, 0, 2] < motion[52, 2 * k, 0, 2] - 0.1
    assert not e.d.warning.number.any()
    return motion


def movie(e):
    from grip_demo import encoder

    _, ctx = window(False)
    ff = None
    try:
        r = Renderer(ctx, e, (1440, 960))
        out = ctx.simple_framebuffer(r.size)
        cam = Camera()
        cam.eye = np.array([-1.49, -0.916, 0.37])
        cam.target = np.array([-2.14, -0.437, 0.162])
        cam.mm = 41
        ff = encoder(out, "Throw-fringe")

        def record(i):
            r.draw(cam, out)
            assert ctx.error == "GL_NO_ERROR"
            if i in (0, 48, 60, 120):
                snapshot(out, f"outputs/fringe/lift-{i}.png")
            ff.stdin.write(out.read())

        a = lift(e, record)
        b = lift(e, None)
        np.testing.assert_array_equal(a, b)
        print("identical motion with and without rendering")
    finally:
        ctx.release()
        glfw.terminate()
        if ff:
            ff.stdin.close()
            assert ff.wait() == 0


if __name__ == "__main__":
    if "--surfaces" in sys.argv:
        surfaces()
        sys.exit(0)
    Path("outputs/fringe").mkdir(parents=True, exist_ok=True)
    with Apartment(look_at_table=True) as e:
        if "--movie" in sys.argv:
            movie(e)
        else:
            views(e, sys.argv[1])
