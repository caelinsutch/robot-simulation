"""Film the live window twice along the same path, with a time-of-day cut."""

import glfw
import numpy as np

from grip_demo import encoder
from realtime import VIEWS, Apartment, Playback, Renderer, snapshot, window


def film(e):
    play = Playback(e)
    _w, ctx = window(False)
    r = Renderer(ctx, e, (1600, 900))
    out = ctx.simple_framebuffer(r.size)
    for _ in range(100):
        play.step()
    c = play.camera
    play.on_key(None, glfw.KEY_W, 0, glfw.PRESS, 0)
    near_eye, near_target = c.eye, c.target
    wide_eye, wide_target, _ = VIEWS[0]
    ff = encoder(r, "Window-Study")
    try:
        for i in range(200):
            play.step()
            play.step()
            # A cosine easing brings the lens to rest when the light switches.
            t = (1 - np.cos(np.pi * i / 100)) * 0.5
            c.daylight = i < 100
            c.eye = (1 - t) * np.array(wide_eye) + t * near_eye
            c.target = (1 - t) * np.array(wide_target) + t * near_target
            c.mm = 26 + 2 * t
            r.draw(c, out)
            ff.stdin.write(out.read())
            if i in (48, 99, 100, 151):
                snapshot(out, f"outputs/window-{i}.png")
            assert ctx.error == "GL_NO_ERROR"
        assert not e.d.warning.number.any()
    finally:
        ff.stdin.close()
        assert ff.wait() == 0
        glfw.terminate()


if __name__ == "__main__":
    with Apartment(look_at_table=True) as env:
        film(env)
