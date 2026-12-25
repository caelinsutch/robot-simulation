"""Drop the maple cube into a filled mug using the normal apartment step."""

import argparse
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from realtime import Apartment, Camera, Renderer, snapshot, window
from tea import fraction
from tea_check import balance

OUT = Path("outputs/floating")


def place(e, index, serving):
    e.reset(seed=3, options={"serving": serving})
    cup = e.tea.cups[index]
    anchor = e.d.body(cup.name).xpos.copy()
    e.d.joint("object_pose").qpos[:] = [*anchor[:2], anchor[2] + 0.105, 1, 0, 0, 0]
    mj.mj_forward(e.m, e.d)
    return cup, anchor


def sheet_volume(cup, body):
    """Integrate rendered height above the solved plane in cubic metres."""
    pos = cup.water[:, :3].astype(float)
    a, b, c = pos.reshape(-1, 3, 3).transpose(1, 0, 2)
    areas = np.cross(b - a, c - a) @ cup.normal / 2
    base = body.xpos - cup.r * 1.045 * body.xmat[2::3]
    heights = (pos - base) @ cup.normal - cup.level * cup.r
    np.testing.assert_allclose(np.linalg.norm(cup.water[:, 3:6], axis=1), 1, atol=1e-6)
    assert areas.min() > 0
    return areas @ heights.reshape(-1, 3).mean(1), heights.max()


def drop(e, index, serving, render=None):
    cup, anchor = place(e, index, serving)
    action = e.normalize(e.d.ctrl)
    displaced = []
    peaks = []
    for k in range(76):
        e.step(action)
        balance(e.tea)
        displaced.append(cup.displaced * 1e6)
        if cup.wave and serving == 0.65:
            residual, peak = sheet_volume(cup, e.d.body(cup.name))
            assert abs(residual) < 1e-9, residual
            peaks.append(peak)
        if render:
            render(cup, anchor, k)
        if k in (0, 7, 15, 40, 75):
            print(
                index,
                k,
                "displacement mL",
                displaced[-1],
                "remaining mL",
                cup.volume * 1e6,
                flush=True,
            )
        assert not e.d.warning.number.any()
        if cup.level < 2.079 and cup.block_water:
            cos = cup.normal @ e.d.body(cup.name).xmat[2::3]
            np.testing.assert_allclose(
                fraction(cup.level, cos) * cup.capacity,
                cup.volume + cup.displaced,
                atol=2e-9,
            )
    assert cup.wave is None
    assert e.tea.entry_air[index, 3] > 0
    if serving == 0.65:
        print("Peak and final crest (mm)", max(peaks) * 1000, peaks[-1] * 1000)
        assert max(peaks) > 0.005 and peaks[-1] < 0.0022
    assert displaced[0] == 0 and max(displaced) > 80
    np.testing.assert_allclose(
        displaced[-10:], e.m.body("cube").mass[0] * 1e3, atol=1.0
    )
    if serving == 1:
        assert cup.volume < cup.initial
    else:
        assert cup.volume == cup.initial


def sensors():
    from PIL import Image

    from arms import MODELS
    from vision import VisionApartment

    OUT.mkdir(exist_ok=True, parents=True)
    for robot in MODELS:
        with VisionApartment(robot=robot) as env:
            e = env.unwrapped
            cup, _ = place(e, 0, 0.65)
            action = e.normalize(e.d.ctrl)
            for _ in range(9):
                e.step(action)
            assert cup.displaced > 124e-6
            color = e.m.geom_rgba[e.block, :3]
            saved = color.copy()
            first = env.observation(None)
            try:
                color[:] = [0.07, 0.9, 0.25]
                altered = env.observation(None)
            finally:
                color[:] = saved
            replay = env.observation(None)
            for name in first:
                np.testing.assert_array_equal(first[name], replay[name])
            assert env.observation_space.contains(first)
            name = env.sensors[0]
            delta = np.max(abs(first[name].astype(int) - altered[name]), axis=2)
            print(robot, name, "dye change", np.count_nonzero(delta > 4), flush=True)
            Image.fromarray(first[name]).save(OUT / f"{robot}-tea.png")
            assert (delta > 4).sum() > 10
            assert env.ctx.error == "GL_NO_ERROR"


def hydrostatics(e):
    import block_water
    from hardwood import HALF, ROUNDING

    side = 2 * (HALF[0] - ROUNDING)
    volume = (
        side**3
        + 6 * side**2 * ROUNDING
        + 3 * np.pi * side * ROUNDING**2
        + 4 * np.pi * ROUNDING**3 / 3
    )
    for i in (0, 1):
        cup, anchor = place(e, i, 0.65)
        d = e.d
        joint = d.joint("object_pose")
        joint.qpos[:3] = anchor
        mj.mj_forward(e.m, d)
        section = block_water.section(cup, d)
        print(
            cup.name,
            "full immersion (mL)",
            section.volume(2.08) * 1e6,
            volume * 1e6,
            flush=True,
        )
        np.testing.assert_allclose(section.volume(2.08), volume, rtol=0.00015)
        np.testing.assert_allclose(section.volume(1.045), volume / 2, rtol=0.00015)
        cup.step(d, e.tea.emit)
        assert cup.block_water
        block_water.apply(e.m, d, cup)
        forces = []
        torque = np.zeros(3)
        for name, j in (("cube", "object_pose"), (cup.name, "free_" + cup.name)):
            b = d.body(name)
            offset = e.m.joint(j).dofadr[0]
            force = d.qfrc_applied[offset : offset + 3]
            torque += (
                np.cross(b.xpos, force)
                + b.xmat.reshape(3, 3) @ d.qfrc_applied[offset + 3 : offset + 6]
            )
            forces.append(force)
        np.testing.assert_allclose(forces[0], [0, 0, 9810 * volume], rtol=0.00015)
        np.testing.assert_allclose(forces[0] + forces[1], 0, atol=1e-12)
        np.testing.assert_allclose(torque, 0, atol=1e-12)
        finish = e.tea.block_finish
        finish.update(d, e.tea.cups)
        assert finish.covered.all()
        joint.qpos[2] += 0.18
        mj.mj_forward(e.m, d)
        cup.displaced = 0
        cup.step(d, e.tea.emit)
        finish.update(d, e.tea.cups)
        assert not finish.covered.any()
        assert finish.film[:, :, 0].min() == 1.0
        e.tea.dry(3600)
        assert not finish.film[:, :, 0].any() and finish.film[:, :, 1].min() == 1.0
        assert not cup.block_water
    e.reset(seed=3)
    assert not e.tea.block_finish.film.any()
    assert not e.tea.entry_air.any()
    # Lower the block by one millimetre per liquid update.
    cup, anchor = place(e, 0, 0.65)
    for height in np.linspace(0.045, 0.005, 41):
        e.d.joint("object_pose").qpos[2] = anchor[2] + height
        mj.mj_forward(e.m, e.d)
        cup.displaced = 0
        cup.step(e.d, e.tea.emit)
        assert cup.wave is None
    assert cup.block_water


def film(e):
    from grip_demo import encoder

    OUT.mkdir(exist_ok=True, parents=True)
    _, ctx = window(False)
    ff = None
    try:
        r = Renderer(ctx, e, (1280, 900))
        out = ctx.simple_framebuffer(r.size)
        c = Camera()
        ff = encoder(out, "Floating-maple")

        def render(cup, anchor, k):
            c.target = anchor + [0, 0, 0.039]
            c.eye = c.target + [-0.073, -0.176, 0.274]
            c.mm = 50
            r.draw(c, out)
            ff.stdin.write(out.read())
            if k in (0, 6, 8, 13, 24, 60):
                snapshot(out, OUT / f"tea-{k}.png")
                saved = cup.water[:, 7].copy()
                cup.water[:, 7] = -1
                r.draw(c, out)
                snapshot(out, OUT / f"water-{k}.png")
                cup.water[:, 7] = saved
            assert ctx.error == "GL_NO_ERROR"

        drop(e, 0, 0.65, render)
    finally:
        ctx.release()
        glfw.terminate()
        if ff:
            ff.stdin.close()
            assert ff.wait() == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--movie", action="store_true")
    parser.add_argument("--cameras", action="store_true")
    args = parser.parse_args()
    if args.cameras:
        sensors()
    with Apartment(look_at_table=True) as env:
        hydrostatics(env)
        if args.movie:
            film(env)
        else:
            drop(env, 1, 1.0)
