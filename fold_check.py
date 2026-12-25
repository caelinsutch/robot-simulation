"""Inspect the material shape of the napkin at rest, in flight and on release."""

import argparse
from pathlib import Path

import glfw
import numpy as np

from realtime import Apartment, Playback, Renderer, snapshot, window


def preview(label):
    folder = Path("outputs/folds")
    folder.mkdir(exist_ok=True, parents=True)
    with Apartment(look_at_table=True) as e:
        p = Playback(e)
        _, ctx = window(False)
        try:
            r = Renderer(ctx, e, (1600, 1000))
            out = ctx.simple_framebuffer(r.size)
            for level, layout in [
                ("tidy", 0),
                ("slight", 7),
                ("busy", 18),
                ("busy", 33),
            ]:
                p.mess, p.layout = level, layout
                p.reset(cloth=True)
                nap = e.fabrics.items["napkin"]
                for _ in range(30):
                    p.step()
                settled = nap.p.copy()
                spread = np.ptp(settled[:, 2])
                assert nap.sleep is not None and np.isfinite(settled).all()
                assert 0.7416 < settled[:, 2].min() < 0.742
                assert (0.0002 if level == "tidy" else 0.003) < spread < 0.016
                c = p.camera
                print(
                    level,
                    layout,
                    "range mm",
                    np.ptp(nap.p[:, 2]) * 1000,
                    "sleep",
                    nap.sleep is not None,
                    flush=True,
                )
                for i, (eye, target, mm) in enumerate(
                    [
                        ((0.389, -0.53, 0.978), (0.699, -0.292, 0.754), 39),
                        ((0.519, -0.659, 0.807), (0.71, -0.282, 0.751), 48),
                    ]
                ):
                    c.eye = np.array(eye)
                    c.target = np.array(target)
                    c.mm = mm
                    r.draw(c, out)
                    snapshot(out, folder / f"{label}-{layout}-{i}.png")
                    assert ctx.error == "GL_NO_ERROR"
                if layout == 18:
                    nap.p[:, 2] = settled[:, 2].min()
                    nap.prev[:] = nap.p
                    nap.sleep = None
                    for _ in range(30):
                        p.step()
                    recovery = np.ptp(nap.p[:, 2])
                    print("After flattening, recovered mm", recovery * 1000)
                    assert recovery > spread * 0.4
                    p.reset(cloth=True)
                    for _ in range(30):
                        p.step()
                    np.testing.assert_allclose(nap.p, settled, atol=1e-6)
        finally:
            ctx.release()
            glfw.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", nargs="?", default="after")
    preview(parser.parse_args().label)
