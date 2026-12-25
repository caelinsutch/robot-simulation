"""Prescribed fabric strokes across articulated steel, plus matched RGB frames."""

from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from appliances import JOINTS, X
from realtime import Apartment, Camera, Renderer, snapshot, window
from steel_wipe import SteelWipe


def stroke(e, cloth, key, pull=False, lift=0, fold=False, angle=0.0, damp=False):
    piece = cloth.piece
    original = piece.p.copy()
    water = cloth.water.copy()
    if damp:
        cloth.water.fill(0.1 * cloth.capacity)
    ice = key == "drawerIce"
    sign = np.sign(JOINTS[key][0] - X)
    u, v = (piece.rest[:, :2] - piece.rest[:, :2].mean(0)).T
    x = (0 if ice else sign * (0.055 if pull else 0.149)) + u
    z = (0.565 if ice and pull else 0.33 if ice else 1.29) + v
    y = np.full_like(
        u, ((2.048 if ice else 2.047) if pull else 2.123) - piece.skin - lift
    )
    if fold:
        y[abs(u) < 0.018] -= 0.018
    steel = e.tea.steel
    steel.last.clear()

    def sample(turn, offset):
        e.d.joint(key).qpos[0] = turn
        mj.mj_forward(e.m, e.d)
        body = e.d.body(key)
        pos = np.stack((X + x, y, z), axis=1).astype(float)
        pos[:, 0 if ice else 2] += offset
        piece.p[:] = (pos - JOINTS[key]) @ body.xmat.reshape(3, 3).T + body.xpos
        steel.step(e.d, cloth)

    sample(0, 0)
    version = steel.version
    sample(angle, 0)
    assert steel.version == version
    for t in np.linspace(0, 0.084, 13)[1:]:
        sample(angle, t)
    piece.p[:] = original
    cloth.water[:] = water
    e.d.joint(key).qpos[0] = 0
    mj.mj_forward(e.m, e.d)
    return steel.left


def checks(e):
    for i, key in enumerate(JOINTS):
        cloth = e.tea.linens["towel" if i != 0 else "napkin"]
        turn = 0.28 if i == 2 else 0.64
        for pull in (False, True):
            e.tea.steel = SteelWipe()
            assert stroke(e, cloth, key, pull, lift=0.01).min() == 1
            dry = stroke(e, cloth, key, pull)
            assert dry.min() < 0.7
            if pull:
                assert dry[:640].min() == 1
                assert dry[648 + i * 48 : 680 + i * 48].min() < 0.7
            else:
                assert dry[640:].min() == 1
            e.tea.steel = SteelWipe()
            moving = stroke(e, cloth, key, pull, angle=turn)
            np.testing.assert_allclose(moving, dry, atol=0.002)
            e.tea.steel = SteelWipe()
            wet = stroke(e, cloth, key, pull, angle=turn, damp=True)
            assert wet.min() < dry.min()
            print(key, pull, dry.min(), wet.min(), flush=True)
    e.tea.steel = SteelWipe()
    folded = stroke(e, cloth, "doorChillR", fold=True)
    assert folded[403, 207] == 1 and folded[403, 195] < 0.7


def render(e):
    folder = Path("outputs/refrigerator")
    folder.mkdir(exist_ok=True, parents=True)
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1200, 800))
        out = ctx.simple_framebuffer(r.size)
        c = Camera()
        c.eye = np.array([-1.99, 1.57, 1.32])
        c.target = np.array([-2.178, 2.12, 1.32])
        c.mm = 72

        def view(name):
            r.draw(c, out)
            snapshot(out, folder / f"{name}.png")
            assert ctx.error == "GL_NO_ERROR"
            return np.frombuffer(out.read(), np.uint8).astype(int)

        e.tea.steel = SteelWipe()
        before = view("oily")
        towel = e.tea.linens["towel"]
        stroke(e, towel, "doorChillR", damp=True, angle=0.45)
        panel = view("panel")
        stroke(e, towel, "doorChillR", pull=True, damp=True)
        handle = view("handle")
        for a, b in ((before, panel), (panel, handle)):
            changed = (abs(a - b) > 4).sum()
            print(changed, flush=True)
            assert changed > 1000
        e.reset(seed=3, options={"mess": "busy", "layout": 18, "cloth": True})
        assert e.tea.steel.left.min() == 1
        np.testing.assert_array_equal(view("reset"), before)
    finally:
        ctx.release()
        glfw.terminate()


def release(e):
    """Release a towel next to the panel and let gravity drive the stroke."""
    towel = e.tea.linens["towel"].piece
    u, v = (towel.rest[:, :2] - towel.rest[:, :2].mean(0)).T
    towel.p[:] = np.stack(
        [X + 0.156 + u, np.full_like(u, 2.123 - towel.skin), 1.36 + v], 1
    )
    towel.prev[:] = towel.p
    towel.sleep = None
    action = e.normalize(e.d.ctrl)
    for _ in range(10):
        e.step(action)
    oil = e.tea.steel.left
    print("Free slide", towel.p[:, 2].mean(), oil.min(), np.sum(oil < 0.8), flush=True)
    assert towel.p[:, 2].mean() < 1.32
    assert np.sum(oil < 0.8) > 100
    assert oil[640:].min() == 1
    assert not e.d.warning.number.any()


if __name__ == "__main__":
    with Apartment(look_at_table=True) as env:
        env.reset(seed=3, options={"mess": "busy", "layout": 18, "cloth": True})
        release(env)
        env.reset(seed=3, options={"mess": "busy", "layout": 18, "cloth": True})
        checks(env)
        render(env)
