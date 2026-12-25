"""Inspect seeded sofa resets, cover overlaps and the first moments under gravity."""

import sys
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from folds import crossings
from lounging import drapes, scatter, throw_index
from realtime import Apartment, Camera, Renderer, snapshot, window

ROOT = Path("outputs/lounge")
ROOT.mkdir(exist_ok=True)


def load_check():
    from upholstery_memory import blanket_support

    flat = np.zeros(60)
    for bank in drapes():
        for p in bank:
            cells, (_, _, force) = blanket_support(p, flat)
            expected = 0.82 * 9.81 * (p[:, 2] > 0.0185).mean()
            np.testing.assert_allclose([cells.sum(), force.sum()], expected)
            assert (cells >= 0).all()
            raised = p.copy()
            raised[:, 2] = 1.25
            assert not blanket_support(raised, flat)[0].any()
    strip = np.tile(
        [[-2.5, -0.25, 0.5575], [-2.3, -0.25, 0.5575], [-2.21, -0.25, 0.3]], (3, 1)
    )
    load, _ = blanket_support(strip, flat)
    np.testing.assert_allclose(load[37], 2 * load[32])
    held, _ = blanket_support(strip, flat, grab=2)
    np.testing.assert_allclose(held.sum(), load.sum() * 8 / 9)
    print("26 drapes, suspended cloth, edge reaction and held hem passed", flush=True)


def supported(e):
    assert e.d.time == 0
    u = e.upholstery
    for branch in u.history:
        np.testing.assert_array_equal(branch, e.d.qpos[u.positions])
    assert not crossings(e.fabrics.items["throw"])
    assert u.nap[:3].max() > 0.1 and np.isfinite(u.nap).all()
    assert not e.d.warning.number.any()
    for k in range(3):
        p = e.fabrics.items[f"pillow{k}"]
        assert np.isin(e.d.contact.geom, p.fill_ids).any(), k
        assert not crossings(p), k
        np.testing.assert_array_equal(p.p, p.prev)
    assert (
        max(
            e.d.joint(e.m.joint(i).name).qpos[0]
            for i in range(e.m.njnt)
            if e.m.joint(i).name.startswith("seat")
        )
        > 0.001
    )


def resting(e, seed):
    e.reset(seed=3, options={"mess": "busy", "layout": seed})
    supported(e)

    def centers():
        return np.array([e.d.joint(f"free_pillow{k}").qpos[:3] for k in range(3)])

    start = centers()
    a = e.normalize(e.d.ctrl)
    for i in range(85):
        e.step(a)
        if i == 29:
            drift = np.linalg.norm(centers() - start, axis=1)
            print(seed, "drift mm", (drift * 1000).round(2), flush=True)
            assert drift.max() < 0.005
        if i in (10, 40, 84):
            for n, p in e.fabrics.items.items():
                if n.startswith("pillow") or n == "throw":
                    assert not crossings(p), (seed, i, n)
    assert not e.d.warning.number.any()
    print("settled", seed, flush=True)


def all_drapes(e):
    """Check one full cycle per level against the fixed reset supports."""
    f = e.fabrics
    for level, bank in zip(("slight", "busy"), drapes(), strict=True):
        for seed in range(len(bank)):
            e.reset(seed=3, options={"mess": level, "layout": seed})
            t = f.items["throw"]
            boxes, extent = f.bounds(e.d)
            start = t.p.copy()
            for tick in range(50):
                t.step(e.d, boxes, extent, f.body, f.planes)
                if tick in (9, 24, 49):
                    assert not crossings(t), (level, seed, tick)
            drift = np.linalg.norm(t.p - start, axis=1)
            print(
                level,
                seed,
                "mean/max shift mm",
                np.round([drift.mean() * 1000, drift.max() * 1000], 2),
                flush=True,
            )


def shared():
    reference = None
    for robot in ("taku", "so101", "piper"):
        with Apartment(robot=robot) as e:
            e.reset(seed=3, options={"mess": "busy", "layout": 18})
            f = e.fabrics.items["throw"].fringe
            pose = np.vstack(
                [
                    e.fabrics.items[n].p
                    for n in ("pillow0", "pillow1", "pillow2", "throw")
                ]
                + [f.p.reshape(-1, 3)]
            )
            if reference is None:
                reference = pose
            np.testing.assert_allclose(pose, reference, atol=1e-6)
            e.reset(seed=3)
            tidy = e.fabrics.items["pillow1"].p.copy()
            for key in ["stage_sofa", "sofa"] if robot == "taku" else ["stage_sofa"]:
                e.reset(seed=3, options={"mess": "busy", "layout": 18, key: True})
                np.testing.assert_array_equal(e.fabrics.items["pillow1"].p, tidy)
            print(robot, "matched", flush=True)


def impression(e):
    """Hold the springs fixed and isolate the contribution from the pile."""
    from PIL import Image

    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1280, 800))
        out = ctx.simple_framebuffer(r.size)
        c = Camera()
        c.eye = np.array([-1.51, -0.08, 1.23])
        c.target = np.array([-2.53, -0.49, 0.55])
        c.mm = 31
        for name in ("draped", "print", "unpressed"):
            if name == "print":
                e.fabrics.items["throw"].enabled = False
            if name == "unpressed":
                e.upholstery.nap.fill(0)
            r.draw(c, out)
            snapshot(out, ROOT / f"{name}.png")
            assert ctx.error == "GL_NO_ERROR"

        def pixels(name):
            with Image.open(ROOT / f"{name}.png") as im:
                return np.asarray(im, dtype=int)

        diff = abs(pixels("print") - pixels("unpressed"))
        print(
            "pixels changed by at least two levels",
            (diff.max(2) >= 2).sum(),
            flush=True,
        )
        assert (diff.max(2) >= 2).sum() > 500
    finally:
        ctx.release()
        glfw.terminate()


def test(e):
    e.reset(seed=3)
    pieces = e.fabrics.items
    throw = pieces["throw"]
    ids = np.hstack([pieces["pillow" + str(i)].fill_ids for i in range(3)])
    for i in range(500):
        scatter(e, "busy" if i % 2 else "slight", i)
        mj.mj_forward(e.m, e.d)
        assert not np.isin(e.d.contact.geom, ids).any(), i
        np.testing.assert_allclose(
            throw.fringe.p[:, 0], throw.fringe.edge(throw.p)[0], atol=1e-7
        )
        assert throw.p[:, 1].min() > -1.049 and throw.p[:, 1].max() < 0.097
    print("500 placements", flush=True)
    for bank in drapes():
        size = len(bank)
        stream = np.array([throw_index(i, size) for i in range(size * 100)])
        assert np.all(np.diff(stream) != 0)
        assert np.all(np.sort(stream.reshape(-1, size), axis=1) == np.arange(size))
        assert len({p.tobytes() for p in bank}) == size
        for points in bank:
            assert points[:, 0].min() > -2.851
            assert points[points[:, 0] < -2.25, 2].min() > 0.55
            throw.p[:] = points
            assert crossings(throw) == 0
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1440, 900))
        out = ctx.simple_framebuffer(r.size)
        c = Camera()
        c.eye = np.array([0.27, -0.71, 1.405])
        c.target = np.array([-2.59, -0.24, 0.69])
        c.mm = 27
        for level, seed in [
            ("tidy", 3),
            ("slight", 7),
            ("busy", 18),
            ("busy", 3),
            ("busy", 27),
            ("busy", 31),
            ("busy", 2),
        ]:
            opts = {"mess": level, "layout": seed}
            e.reset(seed=3, options=opts)
            if level != "tidy":
                supported(e)
            state = e.d.qpos.copy()
            start = throw.p.copy()
            e.reset(seed=3, options=opts)
            np.testing.assert_array_equal(e.d.qpos, state)
            np.testing.assert_array_equal(throw.p, start)
            r.draw(c, out)
            snapshot(out, ROOT / f"{level}-{seed}.png")
            print(level, seed, flush=True)
            assert ctx.error == "GL_NO_ERROR"
    finally:
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    load_check()
    if "--robots" in sys.argv:
        shared()
    else:
        with Apartment(look_at_table=True) as e:
            if "--print" in sys.argv:
                impression(e)
            elif "--drapes" in sys.argv:
                all_drapes(e)
            elif "--settle" in sys.argv:
                for seed in (18, 31, 27, 3, 7):
                    resting(e, seed)
            else:
                test(e)
