"""Measure contact darkness at the same instant in the pillow drop."""

from pathlib import Path
from types import SimpleNamespace

import glfw
import numpy as np

from folds import crossings
from realtime import Apartment, Camera, Renderer, snapshot, window
from throw_contact_check import trial


def check(e):
    root = Path("outputs/lounge")
    root.mkdir(parents=True, exist_ok=True)
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1280, 800))
        out = ctx.simple_framebuffer(r.size)
        cam = Camera()
        cam.eye = np.array([-1.32, -0.87, 1.23])
        cam.target = np.array([-2.52, -0.42, 0.675])
        cam.mm = 33

        def capture(i):
            if i in (0, 10, 28, 50, 54, 58, 70, 88):
                t = e.fabrics.items["throw"]
                mesh = t.draw()[: t.fringe.start, :3]
                shell = t.faces[t.faces[:, 0] < t.fringe.start]
                count = crossings(SimpleNamespace(p=mesh, tri=shell))
                print(i, "visible shell crossings", count, flush=True)
                assert count == 0
            if i != 28:
                return

            def draw(enabled):
                r.shade_folds = enabled
                r.draw(cam, out)
                assert ctx.error == "GL_NO_ERROR"
                snapshot(out, root / ("shaded.png" if enabled else "unshaded.png"))
                return np.frombuffer(out.read(), np.uint8).reshape(-1, 3).astype(float)

            plain = draw(False)
            shaded = draw(True)
            for idx, (field, _) in r.fabric_shadows.items():
                p = r.fabrics[idx][0]
                print(
                    p.name,
                    len(field),
                    field.max(),
                    np.count_nonzero(field > 0.1),
                    flush=True,
                )
                assert np.isfinite(field).all() and field.min() >= 0
                if p.name in ("pillow1", "throw"):
                    assert field.max() > 0.2
            delta = (plain - shaded).mean(1)
            print(
                "Pixels darkened by >= 3 levels",
                (delta >= 3).sum(),
                "peak",
                delta.max(),
                flush=True,
            )
            assert (delta >= 3).sum() > 300
            cam.eye = np.array([-0.99, -0.12, 0.695])
            cam.target = np.array([-2.48, -0.46, 0.61])
            cam.mm = 73
            r.draw(cam, out)
            snapshot(out, root / "contact-side.png")

        trial(e, capture)
    finally:
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    with Apartment(look_at_table=True) as e:
        check(e)
