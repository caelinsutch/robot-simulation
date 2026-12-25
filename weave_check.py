"""Measure texel density against the mesh and render the live pillow drop."""

import sys
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from realtime import Apartment, Camera, Renderer, snapshot, window
from throw_contact_check import trial
from welt_check import validate

ROOT = Path("outputs/weave")
ROOT.mkdir(exist_ok=True, parents=True)


def density(p):
    validate(p)
    n = int(np.sqrt(len(p.ids) // 2))
    grid = p.rest[p.ids].reshape(2, n, n, 3)
    uv = p.vbo[: len(p.ids), 6:].reshape(2, n, n, 2)
    np.testing.assert_array_equal(uv[0], uv[1])
    for axis in (1, 2):
        length = np.linalg.norm(np.diff(grid, axis=axis), axis=-1)
        distance = np.diff(uv[..., 2 - axis], axis=axis)
        assert distance.min() > 0
        # Compare mean physical pitch along each row of cells to panel mean.
        span = np.moveaxis(length, axis, 0).reshape(n - 1, -1).mean(1)
        step = np.moveaxis(distance, axis, 0).reshape(n - 1, -1).mean(1)
        scale = (span / span.sum()) / (step / step.sum())
        print(p.name, axis, scale.min(), scale.max(), flush=True)
        np.testing.assert_allclose(scale, 1, atol=2e-5)


def relief(p):
    """Exercise slack, stretch and compression without moving physical nodes."""
    from unittest.mock import patch

    original = p.p.copy()
    center = original.mean(0)
    uv = p.draw()[:, 6:].copy()
    delta = []
    try:
        for factor in (1.06, 1.0, 0.90):
            p.p[:] = center + factor * (original - center)
            state = p.p.copy()
            with patch.object(p.strain, "gather", lambda _: None):
                before = p.draw().copy()
            after = p.draw().copy()
            np.testing.assert_array_equal(p.p, state)
            np.testing.assert_array_equal(after[:, 6:], uv)
            np.testing.assert_array_equal(after[p.welt.start :], before[p.welt.start :])
            np.testing.assert_allclose(
                np.linalg.norm(after[:, 3:6], axis=1), 1.0, atol=1e-5
            )

            # No visible triangles should flip over under the gather displacement.
            def normals(v):
                a, b, c = v[p.strain.panel_faces, :3].transpose(1, 0, 2)
                return np.cross(b - a, c - a)

            assert (np.sum(normals(before) * normals(after), axis=1) > 0).all()
            offset = np.linalg.norm(after[:, :3] - before[:, :3], axis=1)
            assert offset.max() < 0.002601
            delta.append(offset.max())
        print(
            p.name,
            "maximum gather depth (mm) stretched, resting, compressed",
            np.array(delta) * 1000,
            flush=True,
        )
        assert delta[0] < delta[1] < delta[2]
    finally:
        p.p[:] = original
        p.draw()


def capture(e):
    for k in range(3):
        density(e.fabrics.items[f"pillow{k}"])
    pose = ROOT / "drop.npz"
    if "--capture" in sys.argv:

        def save(i):
            if i != 28:
                return
            np.savez(
                pose,
                q=e.d.qpos,
                nap=e.upholstery.nap,
                fringe=e.fabrics.items["throw"].fringe.p,
                **{k: t.p for k, t in e.fabrics.items.items()},
            )

        trial(e, save, steps=30)
    if not pose.exists():
        raise ValueError("Use --capture for the first run")
    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    with np.load(pose) as data:
        e.d.qpos[:] = data["q"]
        e.upholstery.nap[:] = data["nap"]
        for k, t in e.fabrics.items.items():
            t.p[:] = data[k]
        e.fabrics.items["throw"].fringe.p[:] = data["fringe"]
    mj.mj_forward(e.m, e.d)
    for k in range(3):
        relief(e.fabrics.items[f"pillow{k}"])
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1280, 800))
        out = ctx.simple_framebuffer(r.size)
        cam = Camera()
        for label, eye, target, mm in [
            ("loaded", [-1.32, -0.87, 1.23], [-2.52, -0.42, 0.675], 33),
            ("side", [-0.99, -0.12, 0.695], [-2.48, -0.46, 0.61], 73),
            ("cord", [-1.98, -0.42, 0.80], [-2.34, -0.45, 0.733], 64),
            ("pattern", [-1.84, 0.34, 1.01], [-2.58, 0.74, 0.72], 46),
        ]:
            cam.eye = np.array(eye)
            cam.target = np.array(target)
            cam.mm = mm
            r.draw(cam, out)
            snapshot(out, ROOT / f"{label}.png")
            assert ctx.error == "GL_NO_ERROR"
    finally:
        ctx.release()
        glfw.terminate()


def cameras():
    from PIL import Image

    from vision import VisionApartment

    with VisionApartment(sensors=("head", "wrist", "wrist_left")) as vision:
        obs, _ = vision.reset(seed=3, options={"sofa": True})
        assert vision.observation_space.contains(obs)
        for name in vision.sensors:
            Image.fromarray(obs[name]).save(ROOT / f"{name}.png")
        assert vision.ctx.error == "GL_NO_ERROR"
        print("Taku camera frames", obs["head"].shape, flush=True)


if __name__ == "__main__":
    if "--cameras" in sys.argv:
        cameras()
        sys.exit(0)
    with Apartment(look_at_table=True) as e:
        e.reset(seed=3)
        capture(e)
