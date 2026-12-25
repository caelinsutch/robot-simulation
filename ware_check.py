"""Matched kitchen, mug and dish views from the live renderer."""

import argparse
from pathlib import Path

import glfw
import numpy as np

from realtime import Apartment, Playback, Renderer, snapshot, window
from tableware import dish, mesh, mug
from tea import R, Z


def geometry():
    for index in range(5):
        v, f = dish(index)
        check_faces(v, f)
        # A plate in the stack rests on the flat interior of its neighbour.
        well = v[(v[:, 5] > 0.99) & (np.linalg.norm(v[:, :2], axis=1) < 0.059)]
        np.testing.assert_allclose(well[:, 2] - v[:, 2].min(), 0.0138, atol=1e-7)
    for radius in (0.044, 0.046):
        v, f = mug(radius)
        check_faces(v, f)
        z, r = v[:, 6:].T
        rings = (
            (v[:, 0] > 0)
            & (abs(v[:, 1]) < 1e-9)
            & (r >= 0.87)
            & (r <= 0.911)
            & (z >= -0.754)
        )
        # Match the inner wall to the taper used by the liquid integrator.
        np.testing.assert_allclose(
            np.interp(Z[3:] - 1.045, z[rings][::-1], r[rings][::-1]), R[3:], atol=0.0005
        )
        with np.load(Path(__file__).parent / "assets/live/mug_shadow.npz") as data:
            blocked = data[str(round(radius * 1000))]
        assert len(blocked) == len(v) and np.all((blocked >= 0) & (blocked <= 1))
        x, y, height = v[:, :3].T / radius
        for root in (-0.597, 0.597):
            patch = (abs(x) < 0.11) & (abs(height - root) < 0.16)
            joint = blocked[patch & (y < -0.94) & (y > -1.01)]
            opposite = blocked[patch & (y > 0.94)]
            assert joint.mean() > 0.4 and opposite.max() < 0.01
        loop = v[-56 * 24 :]
        assert (loop[:, 7] > 0.915).all()
    print("Normals, stack pitch and liquid taper passed", flush=True)


def check_faces(v, f):
    assert np.isfinite(v).all()
    np.testing.assert_allclose(np.linalg.norm(v[:, 3:6], axis=1), 1.0, atol=1e-6)
    a, b, c = v[f, :3].transpose(1, 0, 2)
    area = np.cross(b - a, c - a)
    assert (np.einsum("ij,ij->i", area, v[f[:, 0], 3:6]) > 0).all()


def verify_pose(e):
    for name in ["cup", "counter_cup", *(f"plate{i}" for i in range(5))]:
        body = e.d.body(name)
        ids = np.flatnonzero(e.m.geom_bodyid == body.id)
        i = next(j for j in ids if e.m.geom_dataid[j] >= 0 and e.m.geom_matid[j] >= 0)
        v, _ = mesh(e.m, i, name)
        pose = e.d.geom(i)
        pos = v[:, :3] @ pose.xmat.reshape(3, 3).T + pose.xpos
        local = (pos - body.xpos) @ body.xmat.reshape(3, 3)
        expected = (
            dish(int(name[-1]))
            if name.startswith("plate")
            else mug(0.046 if name == "cup" else 0.044)
        )
        np.testing.assert_allclose(local, expected[0][:, :3], atol=1e-7)


def preview(label):
    directory = Path("outputs/ware")
    directory.mkdir(parents=True, exist_ok=True)
    with Apartment(look_at_table=True) as e:
        p = Playback(e, "busy", 18)
        p.reset(cloth=True)
        for _ in range(22):
            p.step()
        verify_pose(e)
        _, ctx = window(False)
        try:
            r = Renderer(ctx, e, (1600, 1000))
            out = ctx.simple_framebuffer(r.size)
            for name, offset, mm in [
                ("cup", (-0.184, -0.294, 0.190), 58),
                ("plate1", (-0.278, -0.415, 0.264), 61),
                ("counter_cup", (-0.405, -0.358, 0.230), 50),
                ("plate3", (-0.63, -1.04, 0.425), 40),
            ]:
                c = p.camera
                c.target = e.d.body(name).xpos.copy()
                c.eye = c.target + offset
                c.mm = mm
                r.draw(c, out)
                snapshot(out, directory / f"{label}-{name}.png")
                assert ctx.error == "GL_NO_ERROR"
        finally:
            ctx.release()
            glfw.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", nargs="?", default="after")
    geometry()
    preview(parser.parse_args().label)
