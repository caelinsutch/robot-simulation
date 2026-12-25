"""Test the live tea setting, viewer transitions and household reset."""

from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from lived_in import Household, arrange, tea_break
from realtime import Apartment, Camera, Playback, Renderer, snapshot, window


def sweep(e, count=100):
    m, d = e.m, e.d
    bodies = {m.body(k).id for k in ("cube", "counter_cup", "teaspoon", "lemon.002")}
    for j in range(count):
        mj.mj_resetDataKeyframe(m, d, m.key("home").id)
        e.fabrics.items["napkin"].reset(m)
        e.fabrics.layout("taku")
        level = "tidy" if j == 0 else "busy" if j % 2 else "slight"
        arrange(e, level, j)
        tea_break(e, level, j)
        mj.mj_forward(m, d)
        napkin = e.fabrics.items["napkin"].p
        assert napkin[:, 1].max() < -0.08
        assert napkin[:, 1].min() > -0.46
        for c in d.contact:
            pair = m.geom_bodyid[c.geom]
            if bodies.intersection(pair) and c.dist < -0.0005:
                raise AssertionError((level, j, [m.body(i).name for i in pair], c.dist))
    print(e.robot, count, "layouts passed", flush=True)


def check(e):
    play = Playback(e, "busy", 18, household=True)

    def key(k, mods=0):
        play.on_key(None, k, 0, glfw.PRESS, mods)

    q = e.d.qpos.copy()

    def pours():
        return np.array([c.initial / c.capacity for c in e.tea.cups])

    levels = pours()
    assert abs(levels[0] - levels[1]) > 1e-4
    key(glfw.KEY_M)
    assert play.household and play.manual and play.layout == 19
    key(glfw.KEY_M, glfw.MOD_SHIFT)
    assert play.mess == "tidy" and play.household
    play.mess, play.layout = "busy", 18
    key(glfw.KEY_R)
    assert not play.household and not play.manual and e.d.body("cube").xpos[2] > 0.74
    key(glfw.KEY_E)
    np.testing.assert_array_equal(e.d.qpos, q)
    np.testing.assert_array_equal(pours(), levels)
    assert isinstance(e.task, Household)
    for _ in range(32):
        play.step()
    assert not e.d.warning.number.any()
    for name, support in (
        ("counter_cup", "tray"),
        ("teaspoon", "tray"),
        ("lemon.002", "tray"),
        ("cube", "basket"),
    ):
        pair = {e.m.body(n).id for n in (name, support)}
        assert any(set(e.m.geom_bodyid[c.geom]) == pair for c in e.d.contact), (
            name,
            e.d.body(name).xpos,
        )
    assert e.fabrics.items["napkin"].enabled
    print(e.robot, "contacts and replay passed", flush=True)
    folder = Path("outputs/household")
    folder.mkdir(exist_ok=True, parents=True)
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1440, 960))
        out = ctx.simple_framebuffer(r.size)

        def photo(name, c):
            r.draw(c, out)
            snapshot(out, folder / f"{e.robot}-{name}.png")
            assert ctx.error == "GL_NO_ERROR"

        key(glfw.KEY_5)
        photo("camera", play.camera)
        if e.robot == "taku":
            c = Camera()
            key(glfw.KEY_T)
            photo("table", play.camera)
            for name, eye, aim, mm in [
                ("tray", [0.228, -0.312, 1.246], [0.73, 0.08, 0.78], 49),
                ("basket", [-1.16, -1.57, 0.953], e.d.body("basket").xpos, 37),
            ]:
                c.eye, c.target, c.mm = np.array(eye), np.array(aim), mm
                photo(name, c)
            play.mess, play.layout = "slight", 7
            key(glfw.KEY_E)
            for _ in range(14):
                play.step()
            photo("slight", play.camera)
        play.serving = 0.5
        key(glfw.KEY_E)
        np.testing.assert_allclose(pours()[0], pours()[1])
    finally:
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    import sys

    for robot in sys.argv[1:] or ("taku", "so101", "piper"):
        with Apartment(look_at_table=True, robot=robot) as env:
            check(env)
            sweep(env)
