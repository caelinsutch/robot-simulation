"""Check physical resets and render matching table and kitchen views."""

import argparse
from pathlib import Path

import glfw
import numpy as np

from arms import MODELS
from realtime import Apartment, Playback, Renderer, snapshot, window


def check(e):
    p = Playback(e)
    base = e.d.joint("object_pose").qpos.copy()
    for k in range(200):
        e.reset(seed=3, options={"layout": k, "mess": "busy" if k % 2 else "slight"})
        np.testing.assert_array_equal(e.d.joint("object_pose").qpos, base)
        towel = e.fabrics.items["towel"]
        assert towel.enabled
        assert 0.80 < towel.p[:, 2].min() < 0.94, (k, towel.p.min(0))
        # A hanging corner can curl under the 60 mm slab.
        y, z = towel.p[:, 1:].T
        assert not ((y > 2.219) & (z > 0.879) & (z < 0.941)).any(), k
        for name, radius in [
            ("counter_cup", 0.079),
            *((f"plate{i}", 0.112) for i in range(5)),
        ]:
            gap = np.linalg.norm(towel.p[:, :2] - e.d.body(name).xpos[:2], axis=1).min()
            assert gap > radius + towel.skin, (k, name, gap)
        fragments = e.crumbs.reshape(2, -1, 30, 8)
        assert fragments.shape[1] == (25 if k % 2 else 8)
        assert np.isfinite(fragments).all()
        for group, (xmin, xmax, ymin, ymax, z) in zip(
            fragments,
            [(0.54, 1.28, -0.78, 0.78, 0.740), (0.55, 3.15, 2.22, 2.94, 0.940)],
            strict=True,
        ):
            x, y, h = group[:, :, :3].T
            assert (x > xmin).all() and (x < xmax).all()
            assert (y > ymin).all() and (y < ymax).all()
            np.testing.assert_allclose(h.min(axis=0), z, atol=1e-7)
        for contact in e.d.contact:
            if contact.dist >= -0.0002:
                continue
            names = tuple(e.m.body(e.m.geom_bodyid[i]).name for i in contact.geom)
            moved = (
                "basket",
                "weight",
                "book",
                "cookbook",
                "cup",
                "plate",
                "lemon",
                "counter_cup",
                "succulent",
                "drawer4",
                "drawer5",
                "pottery",
                "jar_lid",
                "spoon",
                "teaspoon",
                "seltzer",
                "doorChill",
                "drawerIce",
            )
            assert not any(name.startswith(moved) for name in names), (
                k,
                names,
                contact.dist,
            )

    def key(mod=0):
        p.on_key(None, glfw.KEY_M, 0, glfw.PRESS, mod)

    key()
    linen = towel.p.copy()
    pieces = e.crumbs.copy()
    state, marks = e.d.qpos.copy(), e.marks.copy()
    key()
    assert not np.array_equal(e.marks, marks)
    assert not np.array_equal(e.crumbs, pieces)
    p.layout = 1
    p.reset()
    np.testing.assert_array_equal(state, e.d.qpos)
    np.testing.assert_array_equal(marks, e.marks)
    np.testing.assert_array_equal(pieces, e.crumbs)
    np.testing.assert_array_equal(linen, towel.p)
    key(glfw.MOD_SHIFT)
    assert p.mess == "busy"
    key(glfw.MOD_SHIFT)
    assert not towel.enabled
    assert p.mess == "tidy" and not e.marks.any() and not e.crumbs.size
    p.reset(cloth=True)
    p.on_key(None, glfw.KEY_Y, 0, glfw.PRESS, 0)
    eye = p.camera.eye.copy()
    key()
    np.testing.assert_array_equal(p.camera.eye, eye)
    assert p.cloth
    print(e.robot, "200 layouts, replay, shuffle and reset passed", flush=True)


def transfers(e):
    p = Playback(e, "busy", 18)
    for cloth in (True,) if e.bench_pillow else (False, True):
        p.reset(cloth=cloth)
        for _ in range(660):
            p.step()
            if p.finished:
                break
        assert p.finished and p.info["success"] and not p.info["slip"], p.info
        assert not p.info.get("collisions") and not e.d.warning.number.any()
        print(e.robot, p.info["task"], "passed", flush=True)


def preview(e):
    p = Playback(e)
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1920, 1080))
        out = ctx.simple_framebuffer(r.size)
        for level, layout in (("tidy", 0), ("slight", 7), ("busy", 18)):
            p.mess, p.layout = level, layout
            p.reset(cloth=True)
            for _ in range(22):
                p.step()
            for key, label in [("T", "Table"), ("Y", "Kitchen"), ("Z", "Detail")]:
                if key == "Z":
                    c = p.camera
                    c.eye = np.array([0.353, -0.817, 1.116])
                    c.target = np.array([0.708, -0.471, 0.773])
                    c.mm = 44
                else:
                    p.on_key(None, ord(key), 0, glfw.PRESS, 0)
                r.draw(p.camera, out)
                snapshot(out, f"outputs/{label}-{level}.png")
                assert ctx.error == "GL_NO_ERROR"
    finally:
        ctx.release()
        glfw.terminate()


def camera_views():
    from PIL import Image

    from vision import VisionApartment

    columns = []
    for robot in MODELS:
        with VisionApartment(robot=robot) as v:
            rows = []
            for level in ("busy", "tidy"):
                obs, _ = v.reset(seed=3, options={"mess": level, "layout": 18})
                assert v.observation_space.contains(obs)
                assert bool(v.gpu.last_flakes.size) == (level == "busy")
                rows.append(obs[v.sensors[0]])
                if level == "busy":
                    v.unwrapped.crumbs = np.empty((0, 8), "f")
                    clean = v.observation(None)
                    delta = np.abs(rows[0].astype(float) - clean[v.sensors[0]])
                    assert (delta.max(axis=2) > 3).any(), robot
                    print(
                        robot,
                        "crumb pixels above 3/255",
                        (delta.max(axis=2) > 3).sum(),
                        flush=True,
                    )
            columns.append(np.vstack(rows[::-1]))
    Image.fromarray(np.hstack(columns)).save("outputs/Layout-Cameras.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cameras", action="store_true")
    parser.add_argument("--views", action="store_true")
    parser.add_argument("--transfers", action="store_true")
    args = parser.parse_args()
    Path("outputs").mkdir(exist_ok=True)
    for robot in MODELS:
        with Apartment(look_at_table=True, robot=robot) as env:
            check(env)
            if args.views and robot == "taku":
                preview(env)
            if args.transfers:
                transfers(env)
        if args.transfers:
            with Apartment(look_at_table=True, robot=robot, bench_pillow=True) as env:
                transfers(env)
    if args.cameras:
        camera_views()
