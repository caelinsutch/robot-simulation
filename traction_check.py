"""Matched wet and dry pushes, isolated spill and wiping checks."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import glfw
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from grip_demo import encoder
from realtime import Apartment, Camera, Renderer, snapshot, window
from tea_check import balance
from traction import depth

FOLDER = Path("outputs/traction")
CUPS = ("cup", "counter_cup")
OPTIONS = {"mess": "busy", "layout": 18, "cloth": True}


def settle(e):
    e.reset(seed=3, options=OPTIONS)
    hold = e.normalize(e.d.ctrl)
    for _ in range(19):
        e.step(hold)
    return hold


def contacts(e):
    out = [[], []]
    f = e.tea.feet
    for c in e.d.contact:
        a, b = c.geom
        if f.tops[a] and f.foot[b]:
            out[f.foot[b] - 1].append(c.friction[0])
            np.testing.assert_allclose(c.friction[:2], c.friction[0])
            np.testing.assert_allclose(c.friction[2:], [0.003, 0.0001, 0.0001])
    return np.array([np.mean(a) for a in out])


def trial(e, dry, draw=None):
    a = settle(e)
    bodies = [e.d.body(name) for name in CUPS]
    start = np.array([b.xpos.copy() for b in bodies])
    if dry:
        e.tea.dry(3600)
    path = []
    push = np.array([0.417 * 9.81 * e.m.body_mass[b.id] for b in bodies])
    for i in range(45):
        for k, b in enumerate(bodies):
            b.xfrc_applied[0] = push[k] if 7 <= i < 19 else 0.0
        e.step(a)
        if i == 5:
            mu = contacts(e)
        if draw:
            draw(
                i,
                dry,
                1000 * (bodies[0].xpos[0] - start[0, 0]),
                push[0] if 7 <= i < 19 else 0.0,
            )
        path.append([b.xpos.copy() for b in bodies])
        balance(e.tea)
        assert not e.d.warning.number.any()
        assert all(b.xmat[8] > 0.99 for b in bodies)
    displacement = (np.array(path) - start) * 1000
    print(
        e.robot,
        "dry" if dry else "wet",
        "friction",
        mu,
        "force (N)",
        push,
        "travel (mm)",
        displacement[-1, :, 0],
        flush=True,
    )
    assert abs(displacement[-1] - displacement[-5]).max() < 0.1
    if dry:
        np.testing.assert_allclose(mu, 0.47)
        assert abs(displacement).max() < 0.05
    else:
        assert (0.25 < mu).all() and (mu < 0.4).all()
        assert (displacement[-1, :, 0] > 5).all()
    return start, push, displacement


def local(e):
    settle(e)
    t = e.traction
    m = e.m
    feet = e.tea.feet
    p = next(mark for mark in feet.marks if mark.top < 0.8)
    # Isolate the deposited film from the moisture on the mug itself.
    feet.remaining.fill(0)
    t.sync(e.d, e.tea)
    mj.mj_forward(m, e.d)
    before = contacts(e)
    assert before.max() < 0.44
    cloth = e.tea.cloth
    piece = cloth.piece
    local = piece.rest[:, :2] - piece.rest[:, :2].mean(0)
    piece.p[:, :2] = local + p.start
    piece.p[:, 2] = 0.7418 + 0.02 * (local[:, 0] > 0)
    for _ in range(18):
        feet.wipe(cloth)
        cloth.wick([])
    t.sync(e.d, e.tea)
    mj.mj_forward(m, e.d)
    after = contacts(e)
    assert before[0] < after[0] < 0.47 and after[1] == before[1]
    sector = m.pair_friction[t.pairs[:6, 0], 0]
    print("Half-wiped contact coefficients", sector, flush=True)
    assert sector.max() > 0.46 and sector.min() < 0.4
    piece.p[:, 2] = 0.7418
    for _ in range(24):
        feet.wipe(cloth)
    t.sync(e.d, e.tea)
    mj.mj_forward(m, e.d)
    assert contacts(e)[0] > 0.469
    e.tea.dry(3600)
    t.sync(e.d, e.tea)
    np.testing.assert_array_equal(m.pair_friction[t.pairs, 0], t.dry)
    # Put a 1 cm spill under a single plate section. Adjacent plates
    # and the table at a different height stay dry.
    b = e.d.body("plate0")
    xy = b.xpos[:2] + 0.0518 * b.xmat.reshape(3, 3)[:2, 0]
    v = np.pi * 0.01**2 * 0.002
    e.tea.pools.append(np.r_[xy, 0.94, v, 0.01])
    e.tea.cups[1].volume -= v
    t.sync(e.d, e.tea)
    mj.mj_forward(m, e.d)
    assert depth(xy[None], 0.74, [], e.tea.pools)[0] == 0
    plate = m.pair_friction[t.pairs[12:20, 2], 0]
    print("Plate over a small spill", plate, flush=True)
    assert plate[0] < 0.41 and (plate[1:] == 0.44).all()
    assert any(
        m.geom("plate0_foot_0").id in c.geom and c.friction[0] < 0.41
        for c in e.d.contact
    )
    np.testing.assert_array_equal(m.pair_friction[t.pairs[20:], 0], t.dry[20:])
    balance(e.tea)
    e.reset(seed=3)
    np.testing.assert_array_equal(m.pair_friction[t.pairs, 0], t.dry)


def check(e, draw=None):
    wet = trial(e, False, draw)
    dry = trial(e, True, draw)
    np.testing.assert_allclose(wet[0], dry[0], atol=1e-8)
    np.testing.assert_allclose(wet[1], dry[1])
    np.savez(FOLDER / f"{e.robot}.npz", wet=wet[2], dry=dry[2], push=wet[1])
    local(e)


def film(e):
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (864, 768))
        out = ctx.simple_framebuffer(r.size)
        cam = Camera()
        cam.eye = np.array([0.661, -0.89, 1.02])
        cam.target = np.array([0.707, -0.606, 0.791])
        cam.mm = 40
        frames = []
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 27)
        ff = encoder(SimpleNamespace(size=(1728, 768)), "Traction")

        def draw(i, dry, mm, load):
            r.draw(cam, out)
            assert ctx.error == "GL_NO_ERROR"
            if i in (5, 20, 44):
                snapshot(out, FOLDER / f"{'dry' if dry else 'wet'}-{i}.png")
            current = Image.frombytes("RGB", out.size, out.read()).transpose(
                Image.Transpose.FLIP_TOP_BOTTOM
            )
            label = "Dry" if dry else "Damp"
            label += f"    {max(0, mm):.1f} mm"
            if load:
                label += f"    +{load:.2f} N"
            ImageDraw.Draw(current).text(
                (30, 23),
                label,
                font=font,
                fill="white",
                stroke_width=1,
                stroke_fill="#4a3e36",
            )
            if not dry:
                frames.append(current)
                return
            pair = Image.new("RGB", (1728, 768))
            pair.paste(current)
            pair.paste(frames[i], (864, 0))
            if i == 44:
                pair.save(FOLDER / "comparison.png")
            raw = pair.transpose(Image.Transpose.FLIP_TOP_BOTTOM).tobytes()
            for _ in range(12 if i in (0, 44) else 2):
                ff.stdin.write(raw)

        try:
            check(e, draw)
        finally:
            ff.stdin.close()
            assert ff.wait() == 0
    finally:
        ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", default="taku")
    parser.add_argument("--movie", action="store_true")
    args = parser.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    with Apartment(look_at_table=True, robot=args.robot) as e:
        if args.movie:
            film(e)
        else:
            check(e)
