"""Inspect the closed books under direct and indirect light."""

import argparse
from pathlib import Path

import glfw
import numpy as np

from appliance_check import check_selection
from grip_demo import encoder
from realtime import Apartment, Playback, Renderer, snapshot, window


def nudge(e, p, r, out):
    """Nudge the upper end of one book, then let the solver settle the row."""
    p.mess, p.layout = "busy", 18
    p.reset()
    p.on_key(None, glfw.KEY_L, 0, glfw.PRESS, glfw.MOD_SHIFT)
    c = p.camera
    assert c.sensor is None and c.target[1] > 2
    d = e.d
    source = d.body("cookbook1")
    neighbour = d.body("cookbook0")
    c.eye = np.array([-1.476, 1.625, 1.376])
    c.target = np.array([-1.582, 2.589, 1.077])
    c.mm = 41
    check_selection(p, source.xpos, "cookbook1")
    hold = e.normalize(d.ctrl)
    closest = 0.0
    touched = False
    film = encoder(r, "Book-Contact")
    try:
        for k in range(134):
            force = -7 * np.sin((k - 35) * np.pi / 8) if 35 < k < 43 else 0.0
            # Equivalent torque at the centre from 96 mm above the centre of mass.
            source.xfrc_applied[:] = [force, 0, 0, 0, 0.096 * force, 0]
            e.step(hold)
            if k == 34:
                assert source.xmat[-1] > 0.9999 and neighbour.xmat[-1] > 0.9999
            for contact in d.contact:
                ids = set(e.m.geom_bodyid[contact.geom])
                if source.id in ids or neighbour.id in ids:
                    closest = min(closest, contact.dist)
                    touched |= ids == {source.id, neighbour.id}
            if k % 2 == 0:
                r.draw(c, out)
                film.stdin.write(out.read())
                if k in (34, 92):
                    snapshot(out, f"outputs/bindings/push-{k}.png")
        for book in [source, neighbour]:
            assert 0.78 < book.xmat[-1] < 0.97
            assert np.linalg.norm(d.joint("free_" + book.name).qvel) < 0.01
        print(
            e.m.nq,
            e.m.nv,
            "tilt",
            np.degrees(np.arccos([source.xmat[-1], neighbour.xmat[-1]])),
            "max overlap",
            -closest,
            "touched",
            touched,
            flush=True,
        )
        assert touched and closest > -0.002 and not d.warning.number.any()
        assert r.ctx.error == "GL_NO_ERROR"
    finally:
        film.stdin.close()
        assert film.wait() == 0
    p.reset()
    assert source.xmat[-1] > 0.9999 and neighbour.xmat[-1] > 0.9999


def views(e, label, movie):
    folder = Path("outputs/bindings")
    folder.mkdir(exist_ok=True, parents=True)
    p = Playback(e)
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1600, 1000))
        out = ctx.simple_framebuffer(r.size)
        c = p.camera
        p.on_key(None, glfw.KEY_L, 0, glfw.PRESS, 0)
        assert c.sensor is None and c.target[1] < 0
        for k, (eye, target, mm) in enumerate(
            [
                ((0.723, -0.854, 1.16), (1.054, -0.548, 0.775), 38),
                ((1.318, -0.924, 0.889), (1.05, -0.59, 0.768), 63),
                ((-1.85, 1.877, 1.364), (-1.52, 2.603, 1.092), 40),
                ((1.046, -0.712, 1.27), (1.062, -0.56, 0.762), 32),
                ((0.635, -0.564, 0.875), (0.974, -0.527, 0.772), 51),
                ((-1.16, 2.069, 1.43), (-1.535, 2.64, 1.08), 38),
            ]
        ):
            if k == 3:
                p.mess = "busy"
                p.layout = 18
                p.reset(cloth=True)
            if k in (0, 3):
                for _ in range(20):
                    p.step()
            c.eye = np.array(eye)
            c.target = np.array(target)
            c.mm = mm
            r.draw(c, out)
            snapshot(out, folder / f"{label}-{k}.png")
            assert ctx.error == "GL_NO_ERROR"
        if movie:
            nudge(e, p, r, out)
    finally:
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", nargs="?", default="after")
    parser.add_argument("--movie", action="store_true")
    args = parser.parse_args()
    with Apartment(look_at_table=True) as env:
        views(env, args.label, args.movie)
