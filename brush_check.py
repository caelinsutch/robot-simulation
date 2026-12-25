"""Move a 40 N press across the seat using the live viewer's picking path."""

import glfw
import numpy as np

from grip_demo import encoder
from realtime import Apartment, Playback, Renderer, lens, snapshot, window
from recovery_check import ROOT


def sweep(e):
    ROOT.mkdir(exist_ok=True)
    play = Playback(e)
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1280, 720))
        play.pads = r.pads
        out = ctx.simple_framebuffer(r.size)
        c = play.camera
        c.eye = np.array([-1.675, 0.576, 1.089])
        c.target = np.array([-2.443, 0.637, 0.565])
        c.mm = 32
        projection, _ = lens(c.eye, c.target, 10.125 / c.mm, 16 / 9)

        def cursor(y):
            q = projection @ [-2.391, y, 0.55, 1.0]
            return q[:2] / q[3] * [640, -360] + [640, 360]

        play.cursor = cursor(0.337)
        play.select(play.cursor, r.size)
        assert play.grab and e.m.body(play.grab[0]).name.startswith("seat2")
        u = e.upholstery
        ff = encoder(out, "Brushed-seat")
        try:
            for k in range(91):
                if k == 54:
                    play.pick(None, glfw.MOUSE_BUTTON_LEFT, glfw.RELEASE, 0)
                play.cursor = cursor(0.337 + 0.598 * np.clip((k - 6) / 42, 0.0, 1.0))
                play.step()
                if k < 54:
                    np.testing.assert_allclose(
                        e.d.qfrc_applied[u.dofs].sum(), 40.0, atol=1e-6
                    )
                else:
                    assert not e.d.qfrc_applied[u.dofs].any()
                r.draw(c, out)
                ff.stdin.write(out.read())
                if k in (0, 29, 53, 90):
                    snapshot(out, ROOT / f"brush-{k}.png")
                    print(
                        k,
                        e.d.qpos[u.positions[40:60]].max(),
                        u.nap[2, 48:54, :].max(),
                        flush=True,
                    )
                assert ctx.error == "GL_NO_ERROR"
        finally:
            ff.stdin.close()
            assert ff.wait() == 0
        assert np.count_nonzero(u.nap[2, 46:56, :].max(0) > 0.25) > 45
        # Pick the central backrest above the loose throw and release it.
        play.reset()
        c.eye = np.array([-1.74, -0.25, 1.021])
        c.target = np.array([-2.92, -0.25, 0.88])
        c.mm = 44
        play.cursor = np.array([640, 360])
        play.select(play.cursor, r.size)
        assert play.grab and e.m.body(play.grab[0]).name.startswith("back1")
        loaded = 0.0
        for i in range(48):
            if i == 23:
                play.pick(None, glfw.MOUSE_BUTTON_LEFT, glfw.RELEASE, 0)
            play.step()
            back = u.dofs[80:100]
            np.testing.assert_allclose(
                e.d.qfrc_applied[back].sum(), 40.0 if i < 23 else 0.0, atol=1e-6
            )
            sag = e.d.qpos[u.positions[80:100]].max()
            if i in (22, 47):
                r.draw(c, out)
                snapshot(out, ROOT / f"back-{i}.png")
                assert ctx.error == "GL_NO_ERROR"
                print("Backrest", i, "mm", sag * 1000, flush=True)
            if i == 22:
                loaded = sag
        assert 0.025 < loaded < 0.09 and sag < 0.004
        assert u.nap[4].max() > 0.5
        assert not e.d.warning.number.any()
    finally:
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    with Apartment(look_at_table=True) as e:
        sweep(e)
