"""Render matching kitchen studies and check the collision plane."""

import argparse
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from backsplash import FACE, LAMPS, LEFT, RIGHT, tiles
from bindings import ANGLES
from realtime import Apartment, Playback, Renderer, snapshot, window

VIEWS = [
    ((1.34, 1.20, 1.57), (2.22, 2.6, 1.21), 34),
    ((3.18, 1.98, 1.41), (2.995, 2.89, 1.28), 46),
    ((-0.25, 1.82, 1.45), (0.28, 2.768, 1.2), 43),
    ((1.24, 2.486, 1.245), (1.57, 2.894, 1.235), 47),
    ((0.89, 0.04, 1.47), (0.35, 2.59, 1.287), 16),
    ((-1.85, 1.877, 1.364), (-1.52, 2.603, 1.092), 40),
    ((0.668, 2.041, 1.044), (0.774, 2.87, 1.427), 42),
    ((1.79, 2.454, 1.167), (2.204, 2.891, 1.103), 50),
]


def collision(e):
    mesh = list(tiles())
    for row in range(5):
        spans = []
        for points, x, a in mesh:
            if abs(points[:, 2].mean() - (1.011 + 0.132 * row)) > 0.01:
                continue
            assert abs(points[:, 1].min() - FACE) < 0.001
            spans.append((x - a, x + a))
        assert len(spans) in (21, 22)
        np.testing.assert_allclose(spans[0][0], LEFT + 0.0066)
        np.testing.assert_allclose(spans[-1][-1], RIGHT - 0.0066)
        np.testing.assert_allclose(
            np.array(spans)[1:, 0] - np.array(spans)[:-1, 1], 0.0032
        )
    e.reset(seed=3)
    j = e.d.joint("free_book1")
    a = -ANGLES[1] / 2
    j.qpos[:] = [1.616, FACE - 0.142 - 0.028, 0.9551, np.cos(a), 0, 0, np.sin(a)]
    j.qvel[1] = 0.90
    wall = e.m.geom("backsplash").id
    body = e.m.body("book1").id
    closest = 1.0
    for _ in range(round(0.25 / e.m.opt.timestep)):
        mj.mj_step(e.m, e.d)
        for contact in e.d.contact:
            if wall in contact.geom and body in e.m.geom_bodyid[contact.geom]:
                closest = min(closest, contact.dist)
    print(len(mesh), "tiles, contact gap in mm", round(closest * 1000, 3), flush=True)
    assert (
        -0.002 < closest <= 0.0
        and abs(j.qvel[1]) < 0.02
        and not e.d.warning.number.any()
    )


def compare(p, r, out, folder, label):
    c = p.camera
    for day in (True, False):
        c.daylight = day
        c.eye = np.array([0.441, 1.121, 1.321])
        c.target = np.array([0.35, 2.742, 1.17])
        c.mm = 24
        frames = []
        powers = []
        for _ in range(3):
            r.draw(c, out)
            frames.append(np.frombuffer(out.read(), np.uint8).astype(float))
            powers.append(
                np.frombuffer(r.transfer.points.color_attachments[2].read(), np.float32)
                .reshape(-1, 4)[:, :3]
                .copy()
            )
            if not c.task_lights:
                snapshot(out, folder / f"{label}-off-{day}.png")
            elif len(frames) == 1:
                snapshot(out, folder / f"{label}-on-{day}.png")
            p.on_key(None, glfw.KEY_U, 0, glfw.PRESS, 0)
        p.on_key(None, glfw.KEY_U, 0, glfw.PRESS, 0)
        gain = (frames[0] - frames[1]).mean()
        bounce = (powers[0] - powers[1]).sum()
        print(
            "day",
            day,
            "mean RGB increase",
            round(gain, 2),
            "extra reflected power",
            round(bounce, 5),
            flush=True,
        )
        assert gain > 1 and bounce > 0 and abs(frames[0] - frames[2]).mean() < 0.01
        assert c.task_lights and r.ctx.error == "GL_NO_ERROR"


def moving_shadow(e, r, c, out):
    # Aim at the pulled-out volume from the nearest light sample. Query
    # the shadow texel on that ray, then move only the book and repeat.
    from bindings import ROW

    j = e.d.joint("free_cookbook1")
    start = j.qpos.copy()
    top = start[:3].copy()
    top[2] += ROW[1][1] / 2
    source = LAMPS[0, :3]
    offset = (top[:2] - source[:2]) / (3 * (source[2] - top[2]))
    x, y = (240 * (0.5 + offset)).astype(int)
    height = []
    for delta in (0.0, -0.205, 0.0):
        j.qpos[:] = start
        j.qpos[1] += delta
        mj.mj_forward(e.m, e.d)
        r.draw(c, out)
        atlas = np.frombuffer(r.drape_depth.read(), "f").reshape(-1, 960)
        raw = atlas[680 + y, x]
        height.append(source[2] - 1 / ((1 - raw) / 0.035 + raw / 1.1))
    print("Projected top heights in m", np.round(height, 4), flush=True)
    assert abs(height[0] - top[2]) < 0.008 and height[1] < height[0] - 0.14
    assert abs(height[2] - height[0]) < 1e-5 and r.ctx.error == "GL_NO_ERROR"


def capture(label):
    folder = Path("outputs/tile")
    folder.mkdir(exist_ok=True, parents=True)
    with Apartment(look_at_table=True) as e:
        collision(e)
        p = Playback(e, "busy", 18)
        _, ctx = window(False)
        try:
            r = Renderer(ctx, e, (1600, 900))
            out = ctx.simple_framebuffer(r.size)
            c = p.camera
            for day in (True, False):
                c.daylight = day
                for i, (eye, target, mm) in enumerate(VIEWS):
                    c.eye = np.array(eye)
                    c.target = np.array(target)
                    c.mm = mm
                    r.draw(c, out, reuse_shadows=i != 0)
                    snapshot(
                        out, folder / f"{label}-{'day' if day else 'dusk'}-{i}.png"
                    )
                    assert ctx.error == "GL_NO_ERROR"
            compare(p, r, out, folder, label)
            moving_shadow(e, r, c, out)
        finally:
            ctx.release()
            glfw.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", nargs="?", default="after")
    capture(parser.parse_args().label)
