"""Inspect the same ceramics under different histories without moving the camera."""

from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from realtime import Apartment, Camera, Renderer, snapshot, window


def check(e):
    folder = Path("outputs/residue")
    folder.mkdir(exist_ok=True, parents=True)

    def reset(level, seed):
        e.reset(seed=3, options={"household": True, "mess": level, "layout": seed})
        return e.marks.copy()

    original = reset("busy", 18)
    slight = reset("slight", 7)
    other = reset("busy", 37)
    assert not reset("tidy", 7).any()
    np.testing.assert_array_equal(original, reset("busy", 18))
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1200, 800))
        out = ctx.simple_framebuffer(r.size)
        c = Camera()

        def photo(label):
            r.draw(c, out)
            assert ctx.error == "GL_NO_ERROR"
            snapshot(out, folder / f"{label}.png")
            return np.frombuffer(out.read(), np.uint8).astype(int)

        for item, offset, mm in [
            ("plate3", [0.08, -0.255, 0.391], 55),
            ("cup", [0.285, 0, 0.143], 58),
            ("cup", [-0.285, 0, 0.143], 58),
        ]:
            c.target = e.d.body(item).xpos.copy()
            c.eye = c.target + e.d.body(item).xmat.reshape(3, 3) @ offset
            c.mm = mm
            name = item if offset[0] > 0 else "reverse"
            for label, marks in [
                ("clean", 0),
                ("18", original),
                ("37", other),
                ("light", slight),
            ]:
                e.marks[:] = marks
                pixels = photo(f"{name}-{label}")
                if label == "clean":
                    clean = pixels
                else:
                    delta = np.count_nonzero(abs(pixels - clean) > 6)
                    print(name, label, delta, flush=True)
                    if label == "light" and item == "plate3":
                        assert delta == 0
                    if label != "light":
                        assert delta > 100
        e.marks[:] = original
        # Rotate the mug in place. Check that the tea run moves with
        # the handle from the fixed reverse camera.
        q = e.d.joint("free_cup").qpos
        q[3:] = [q[6], 0, 0, -q[3]]
        mj.mj_forward(e.m, e.d)
        photo("turned")
    finally:
        glfw.terminate()


if __name__ == "__main__":
    with Apartment(look_at_table=True) as e:
        check(e)
