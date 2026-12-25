"""Pressure and pinch frames with matched views for textile shading."""

import sys
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from realtime import Apartment, Playback, Renderer, snapshot, window

ROOT = Path("outputs/creases")
ROOT.mkdir(exist_ok=True, parents=True)


def frames(e, play, small):
    name = "pillow3" if small else "pillow0"
    p = e.fabrics.items[name]
    if not small:
        play.on_key(None, glfw.KEY_P, 0, glfw.PRESS, 0)
    indices = [100, 194, 245, 274, 360, 480] if small else [0, 54, 138]

    def compatible(tick):
        path = ROOT / f"{name}-{tick}.npz"
        if not path.exists():
            return False
        with np.load(path) as frame:
            return frame["q"].shape == e.d.qpos.shape and all(
                k in frame and frame[k].shape == v.p.shape
                for k, v in e.fabrics.items.items()
            )

    if "--record" in sys.argv or not all(map(compatible, indices)):
        for tick in range(indices[-1] + 1):
            play.step()
            if tick in indices:
                print(name, tick, e.fabrics.pinch.piece is p, flush=True)
                np.savez(
                    ROOT / f"{name}-{tick}.npz",
                    q=e.d.qpos,
                    **{k: v.p for k, v in e.fabrics.items.items()},
                )
            if small and tick == 274:
                assert e.fabrics.pinch.piece is p
    return p, indices


def inspect(e, play, p, indices, small):
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1440, 960))
        view = ctx.simple_framebuffer(r.size)
        wrist = ctx.simple_framebuffer((640, 480))
        field, buffer = next(
            pair for i, pair in r.strain.items() if r.fabrics[i][0] is p
        )
        # A rotation and translation of the undeformed panel must stay neutral.
        rotated = p.rest[:, [1, 2, 0]] + np.array([1.0, 2.0, 0.1])
        assert np.max(abs(field.sample(rotated))) < 2e-5
        np.testing.assert_allclose(field.sample(rotated * 0.9), 0.1, atol=2e-5)
        np.testing.assert_allclose(field.sample(rotated * 1.1), -0.1, atol=2e-5)
        for tick in indices:
            with np.load(ROOT / f"{p.name}-{tick}.npz") as frame:
                e.d.qpos[:] = frame["q"]
                for name, piece in e.fabrics.items.items():
                    piece.p[:] = frame[name]
            mj.mj_forward(e.m, e.d)
            cam = play.camera
            if not small:
                cam.eye = np.array([-1.88, -1.66, 1.132])
                cam.target = np.array([-2.688, -1.327, 0.757])
                cam.mm = 38
            cam.sensor = None
            r.draw(cam, view)
            out = ROOT / f"{p.name}-{tick}"
            snapshot(view, str(out) + ".png")
            assert np.isfinite(field.data).all()
            high = field.data[: field.count // 2].max(axis=1)
            print(p.name, tick, "90th percentile", np.quantile(high, 0.9), flush=True)
            if not small:
                if tick == 54:
                    assert np.median(high) > 0.04
                else:
                    assert np.quantile(high, 0.9) < 0.02
            if small:
                cam.sensor = "wrist"
                r.draw(cam, wrist, reuse_shadows=True)
                snapshot(wrist, str(out) + "-wrist.png")
            if tick in (54, 194, 360):
                buffer.clear()
                target = wrist if small else view
                with_folds = np.frombuffer(target.read(), np.uint8).astype(float)
                r.draw(cam, target, reuse_shadows=True)
                delta = abs(with_folds - np.frombuffer(target.read(), np.uint8))
                assert np.count_nonzero(delta > 3) > 1500
                snapshot(target, str(out) + "-plain.png")
            assert ctx.error == "GL_NO_ERROR"
    finally:
        ctx.release()
        glfw.terminate()


def press_movie(e, play):
    from folds import crossings
    from grip_demo import encoder

    play.on_key(None, glfw.KEY_P, 0, glfw.PRESS, 0)
    cam = play.camera
    cam.eye = np.array([-1.97, -1.7, 1.116])
    cam.target = np.array([-2.688, -1.327, 0.798])
    cam.mm = 32
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1280, 960))
        view = ctx.simple_framebuffer(r.size)
        field, buffer = next(
            pair for i, pair in r.strain.items() if r.fabrics[i][0].name == "pillow0"
        )
        ff = encoder(view, "Cover-pressure")
        stats = []
        try:
            for tick in range(150):
                play.step()
                assert not crossings(e.fabrics.items["pillow0"])
                r.draw(cam, view)
                raw = view.read()
                ff.stdin.write(raw)
                stats.append(
                    (
                        tick,
                        *np.quantile(
                            field.data[: field.count // 2].max(axis=1), [0.5, 0.9, 0.99]
                        ),
                    )
                )
                if tick in (0, 54, 138):
                    buffer.clear()
                    r.draw(cam, view, reuse_shadows=True)
                    diff = np.abs(
                        np.frombuffer(raw, np.uint8).astype(float)
                        - np.frombuffer(view.read(), np.uint8)
                    )
                    print(
                        "Frame",
                        tick,
                        "changed channels",
                        np.count_nonzero(diff > 3),
                        flush=True,
                    )
                    if tick == 54:
                        assert np.count_nonzero(diff > 3) > 15000
                assert ctx.error == "GL_NO_ERROR"
        finally:
            ff.stdin.close()
            assert ff.wait() == 0
        np.savetxt(
            ROOT / "press.csv", stats, delimiter=",", header="tick,median,p90,p99"
        )
        assert not e.d.warning.number.any()
        assert stats[54][1] > stats[138][1] + 0.04
    finally:
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    for small in [False, True]:
        with Apartment(
            look_at_table=True,
            robot="piper" if small else "taku",
            bench_pillow=small,
            flat=small,
        ) as e:
            play = Playback(e)
            if "--movie" in sys.argv:
                press_movie(e, play)
                break
            p, indices = frames(e, play, small)
            inspect(e, play, p, indices, small)
