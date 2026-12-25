"""Drive isolated production tip shapes over old rings under MuJoCo contact."""

from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from pad_residue import PadResidue
from realtime import Apartment, Camera, Renderer, snapshot, window

OUT = Path("outputs/pads")


def sweep(e, index):
    feet = e.tea.feet
    tip = e.fabrics.pinch.tips[0, 0]
    shape = {2: "sphere", 3: "capsule", 6: "box"}[e.m.geom_type[tip]]
    size = e.m.geom_size[tip]
    dimensions = " ".join(map(str, size[size > 0]))
    height = size[2] or size[0] + size[1]
    m = mj.MjModel.from_xml_string(f"""<mujoco><worldbody>
    <geom type="box" size=".2 .2 .01" pos="0 0 -.01"/>
    <body><freejoint/><geom type="{shape}" size="{dimensions}" mass=".15"/></body>
    </worldbody></mujoco>""")
    d = mj.MjData(m)
    top = 0.74 if index == 0 else 0.94
    center = e.marks[index, :2]
    m.geom_pos[0] = [*center, top - 0.01]
    # The free body follows a prescribed horizontal velocity at each sample.
    pads = PadResidue(m, [1], np.array([top, 0]), e.marks, feet.clean)
    for gap, speed in ((0.002, 0.10), (-0.00008, 0.0), (-0.00008, 0.10)):
        for off in np.arange(0.005, 0.088, 0.002):
            d.qpos[:3] = [*center + [off, 0], top + height + gap]
            d.qvel[0] = speed
            mj.mj_forward(m, d)
            assert (d.ncon > 0) == (gap < 0)
            pads.step(d, 0.02)
        if gap > 0 or not speed:
            assert not pads.trail.any() and np.all(feet.clean == 1)
    deposit = pads.trail[index]
    removed = ((1 - feet.clean) * pads.source).sum()
    np.testing.assert_allclose(
        deposit.sum() + sum(pads.carried.values()), removed, rtol=1e-4
    )
    assert deposit.sum() > 0
    assert np.all(feet.clean[np.arange(4) != index] == 1)
    x = np.average(pads.axis, weights=deposit.sum(0))
    assert x > e.marks[index, 2]
    print(
        e.robot,
        shape,
        index,
        "coverage removed, redeposited, downstream mm",
        removed,
        deposit.sum(),
        (x - e.marks[index, 2]) * 1000,
        flush=True,
    )
    # A tiny bounce preserves the pad load without drawing through the air.
    saved = pads.carried.copy()
    assert saved and sum(saved.values()) > 0
    trail = pads.trail.copy()
    d.qpos[2] += 0.0005
    d.time += 0.004
    mj.mj_forward(m, d)
    assert not d.ncon
    pads.step(d, 0.004)
    assert pads.carried == saved
    np.testing.assert_array_equal(pads.trail, trail)
    d.time += 0.04
    pads.step(d, 0.004)
    assert not pads.carried
    d.qpos[2] -= 0.0005
    mj.mj_forward(m, d)
    pads.step(d, 0.004)
    assert pads.carried
    d.qpos[2] += 0.01
    mj.mj_forward(m, d)
    pads.step(d, 0.02)
    assert not pads.carried
    feet.pads.trail[:] = pads.trail


def views(e):
    OUT.mkdir(parents=True, exist_ok=True)
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1120, 760))
        out = ctx.simple_framebuffer(r.size)
        c = Camera()
        c.target = np.r_[e.marks[0, :2] + [0.045, 0], 0.74]
        c.eye = c.target + [-0.038, -0.084, 0.151]
        c.mm = 56
        feet = e.tea.feet

        def render(name):
            r.draw(c, out)
            snapshot(out, OUT / f"{e.robot}-{name}.png")
            assert ctx.error == "GL_NO_ERROR"
            return np.frombuffer(out.read(), np.uint8).astype(float)

        after = render("after")
        mask = feet.clean.copy()
        trail = feet.pads.trail.copy()
        feet.pads.trail.fill(0)
        lifted = render("lifted")
        feet.clean.fill(1)
        before = render("before")
        assert np.sum(abs(after - lifted) > 3) > 100
        assert np.sum(abs(before - lifted) > 3) > 100
        feet.clean[:] = mask
        feet.pads.trail[:] = trail
    finally:
        ctx.release()
        glfw.terminate()


def wipe(e, index):
    feet = e.tea.feet
    cloth = e.tea.linens["napkin" if not index else "towel"]
    p = cloth.piece.p
    p[:, :2] += e.marks[index, :2] + [0.05, 0] - p[:, :2].mean(0)
    p[:, 2] = 0.7418 if not index else 0.94 + cloth.piece.skin
    start = feet.pads.trail.copy()
    feet.wipe(cloth)
    feet.wipe(cloth)
    np.testing.assert_array_equal(feet.pads.trail, start)
    for _ in range(24):
        p[:, 1] += 0.004
        feet.wipe(cloth)
    fraction = feet.pads.trail.sum() / start.sum()
    print(e.robot, index, "after dry wipe", fraction, flush=True)
    assert 0 < fraction < 0.95


if __name__ == "__main__":
    import sys

    for bot in sys.argv[1:] or ("taku", "so101", "piper"):
        with Apartment(look_at_table=True, robot=bot) as e:
            e.reset(seed=3, options={"mess": "busy", "layout": 7, "cloth": True})
            for j in (2, 0):
                e.tea.feet.clean.fill(1)
                sweep(e, j)
                if j == 0:
                    views(e)
                wipe(e, j)
            e.reset(seed=3, options={"mess": "busy", "layout": 7})
            assert not e.tea.feet.pads.trail.any() and np.all(e.tea.feet.clean == 1)
