"""Record pillow loading and check that the filling rebounds after unloading."""

import glfw
import numpy as np

from cushions import compress
from folds import crossings
from grip_demo import encoder
from realtime import Apartment, Playback, Renderer, snapshot, window


def test(play, r=None, load=5.0):
    play.on_key(None, glfw.KEY_P, 0, glfw.PRESS, 0)
    e = play.env
    if load != 5.0:
        play.controls = compress(e, load)
    p = e.fabrics.items["pillow0"]
    if r:
        out = r.ctx.simple_framebuffer(r.size)
        ff = encoder(r, "Pillow")
    history = []
    try:
        for tick in range(150):
            play.step()
            # Resolve opposite cell pairs in the moving pillow frame.
            local = e.d.xpos[p.cells] @ e.d.xmat[p.body].reshape(3, 3)
            spans = [
                np.diff(local[:, i].reshape(-1, 2, 2**i), axis=1).mean()
                for i in range(3)
            ]
            history.append(spans)
            assert crossings(p) == 0, tick
            if r and tick % 2 == 0:
                r.draw(play.camera, out)
                ff.stdin.write(out.read())
                if tick in (0, 12, 54, 138):
                    snapshot(out, f"outputs/pillow-{tick}.png")
    finally:
        if r:
            ff.stdin.close()
            assert ff.wait() == 0
    history = np.array(history) * 1000
    start = history[0]
    pressed = history[40:65].mean(0)
    recovered = history[-10:].mean(0)
    print(
        f"{load:g} kg equivalent, cell spacing (mm) before, loaded and released",
        start.round(1),
        pressed.round(1),
        recovered.round(1),
        flush=True,
    )
    assert not e.d.warning.number.any()
    assert np.max(abs(start - recovered)) < 12
    if load == 5:
        assert np.ptp(history[40:65, 2]) < 3  # No prolonged bouncing under load.
        assert 70 < pressed[2] < 160
        assert np.all(pressed[:2] > start[:2] + 0.5)
    return recovered[2] - pressed[2]


if __name__ == "__main__":
    import sys

    with Apartment(look_at_table=True) as e:
        if "--check" in sys.argv:
            play = Playback(e)
            high, medium, low = [test(play, load=load) for load in (5.0, 2.5, 1.0)]
            assert high > medium > low > 0
        else:
            w, ctx = window(False)
            try:
                test(Playback(e), Renderer(ctx, e, (1920, 1080)))
            finally:
                glfw.terminate()
