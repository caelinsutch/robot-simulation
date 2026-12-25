"""Ball impact, material memory and camera appearance from the same state."""

from pathlib import Path

import glfw
import numpy as np

from realtime import Apartment, Playback, Renderer, snapshot, window
from upholstery_memory import MODULI, TIMES

ROOT = Path("outputs/recovery")


def relaxation(e):
    # Isolate a single cell in a displacement-controlled 22 mm compression.
    d = e.d
    u = e.upholstery
    start = d.qpos.copy()
    d.qpos[u.positions[0]] = 0.022
    throw = e.fabrics.items["throw"]
    for i in range(1, 101):
        u.advance(d, throw.p, 0.02)
        np.testing.assert_allclose(
            u.history[:, 0], 0.022 * (1 - np.exp(-0.02 * i / TIMES)), atol=1e-12
        )
    d.qpos[:] = start
    u.apply(d)
    assert 1.4 < d.qfrc_applied[u.dofs[0]] < 1.65
    d.qfrc_applied.fill(0)
    for _ in range(50):
        u.advance(d, throw.p, 0.02)
    assert 0.10 < MODULI @ u.history[:, 0] < 0.15


def check(e):
    ROOT.mkdir(exist_ok=True)
    p = Playback(e)
    relaxation(e)
    p.reset(cushion=True)
    u = e.upholstery
    assert not u.nap.any() and not u.history.any()
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1280, 800))
        view = ctx.simple_framebuffer(r.size)
        c = p.camera
        c.eye = np.array([-1.725, 0.485, 0.921])
        c.target = np.array([-2.405, 0.618, 0.555])
        c.mm = 40
        history = []
        for tick in range(136):
            p.step()
            q = e.d.qpos[u.positions[40:60]]
            history.append((tick, q.max() * 1000, u.nap[2, 43:59, 30:50].max()))
            if tick in (0, 65, 98, 135):
                r.draw(c, view)
                snapshot(view, ROOT / f"{tick}.png")
                print(history[-1], flush=True)
                if tick == 135:
                    wet = view.read()
                    saved = u.nap.copy()
                    u.nap.fill(0)
                    r.draw(c, view, reuse_shadows=True)
                    snapshot(view, ROOT / "control.png")
                    delta = abs(
                        np.frombuffer(wet, np.uint8).astype(int)
                        - np.frombuffer(view.read(), np.uint8)
                    )
                    print(
                        "Changed channels",
                        np.count_nonzero(delta > 2),
                        "max",
                        delta.max(),
                        flush=True,
                    )
                    assert np.count_nonzero(delta > 2) > 500
                    u.nap[:] = saved
            assert ctx.error == "GL_NO_ERROR"
        np.savetxt(
            ROOT / "recovery.csv",
            history,
            delimiter=",",
            header="tick,compression_mm,pile",
        )
        assert history[0][2] == 0 and history[65][2] > 0.4 and history[135][2] > 0.3
        assert not e.d.warning.number.any()
        # With positions and contacts frozen the unloaded patch should fade.
        before = u.nap[2, 43:59, 30:50].copy()
        u.advance(e.d, e.fabrics.items["throw"].p, 15.0)
        assert u.nap[2, 43:59, 30:50].max() < before.max() * 0.42
        r.draw(c, view, reuse_shadows=True)
        snapshot(view, ROOT / "faded.png")
        e.reset(seed=3)
        assert not u.nap.any() and not u.history.any()
    finally:
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    with Apartment(look_at_table=True) as e:
        check(e)
