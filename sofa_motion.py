"""Exercise each full-size pillow through the actual viewer picking path."""

from pathlib import Path

import glfw
import numpy as np

from folds import crossings
from grip_demo import encoder
from realtime import Apartment, Playback, Renderer, lens, snapshot, window


def record(e):
    Path("outputs/sofa").mkdir(exist_ok=True, parents=True)
    _w, ctx = window(False)
    play = Playback(e)
    r = Renderer(ctx, e, (1920, 1080))
    out = ctx.simple_framebuffer(r.size)
    play.pads = r.pads
    play.manual = True
    play.hold = e.normalize(e.d.ctrl)
    for _ in range(70):
        play.step()
    c = play.camera
    c.preset(1)
    c.target[2] = 0.84
    r.draw(c, out)
    snapshot(out, "outputs/Sofa.png")
    ff = encoder(r, "Sofa-Motion")
    try:
        for k, (eye, target, mm, delta) in enumerate(
            [
                ((-1.47, -0.54, 1.01), (-2.68, -1.24, 0.84), 33, (80, -136)),
                ((-1.02, -0.29, 1.14), (-2.66, 0.494, 0.825), 35, (-126, -112)),
                ((-1.49, 0.27, 1.2), (-2.62, 0.73, 0.82), 31, (-133, -165)),
            ]
        ):
            c.eye, c.target, c.mm = np.array(eye), np.array(target), mm
            piece = e.fabrics.items["pillow" + str(k)]
            point = e.d.xpos[piece.body].copy()
            vp = lens(c.eye, c.target, 10.125 / mm, 16 / 9)[0]
            p = vp @ np.r_[point, 1]
            start = p[:2] / p[3] * [640, -360] + [640, 360]
            hits = []
            for t in range(168):
                if t == 16:
                    play.cursor = start
                    play.select(start, (1280, 720))
                    print(k, play.grab[0], piece.body, flush=True)
                    assert play.grab[0] == piece.body
                if 16 <= t < 79:
                    frac = 0.5 - 0.5 * np.cos(np.pi * np.clip((t - 16) / 48, 0, 1))
                    play.cursor = start + np.array(delta) * frac
                if t == 79:
                    play.pick(None, glfw.MOUSE_BUTTON_LEFT, glfw.RELEASE, 0)
                play.step()
                if crossings(piece):
                    hits.append(t)
                if t % 2 == 0:
                    r.draw(c, out)
                    ff.stdin.write(out.read())
                    if t in (0, 74, 158):
                        snapshot(out, f"outputs/sofa/shot{k}-{t}.png")
                        print(t, e.d.xpos[piece.body].round(3), flush=True)
                    assert ctx.error == "GL_NO_ERROR"
            print("crossings", k, hits[:10], flush=True)
            assert not hits, (k, hits)
        assert not e.d.warning.number.any()
    finally:
        ff.stdin.close()
        assert ff.wait() == 0
        glfw.terminate()


if __name__ == "__main__":
    with Apartment(look_at_table=True) as e:
        record(e)
