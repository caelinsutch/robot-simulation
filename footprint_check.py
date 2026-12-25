"""Lift both mugs under force and inspect the water left on each surface."""

from pathlib import Path

import glfw
import numpy as np

from realtime import Apartment, Camera, Renderer, snapshot, window
from tea_check import balance


def angular(e):
    """Isolate ceramic yaw and tilt without disturbing a resting mug."""
    from drying import FLUX
    from footprints import SECTORS, Print

    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    feet = e.tea.feet
    initial = feet.remaining.copy()
    np.testing.assert_allclose(initial.sum(1), feet.initial, atol=1e-18)
    assert (initial.std(1) > 0.2 * initial.mean(1)).all()

    def imprint(rotation):
        feet.remaining[:] = initial
        p = Print(
            np.zeros(2), np.zeros(2), 0.74, 0.771 * feet.radius[0], rotation[:2, 2]
        )
        feet.transfer(0, p, rotation, 0.5, feet.initial[0])
        np.testing.assert_allclose(
            feet.remaining.sum() + p.water, feet.initial.sum(), atol=1e-18
        )
        np.testing.assert_array_equal(p.film, p.mineral)
        return p.film

    a = imprint(np.eye(3))
    b = imprint(np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]))
    np.testing.assert_allclose(b, np.roll(a, SECTORS // 4), atol=1e-21)
    c, s = np.cos(0.02), np.sin(0.02)
    tilted = imprint(np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]))
    assert tilted[0] > 0 and not tilted[SECTORS // 4 : 3 * SECTORS // 4].any()
    feet.remaining[:] = initial
    feet.dry(0.7 * feet.initial[0] / feet.area[0] / FLUX)
    assert 0 < np.count_nonzero(feet.remaining[0]) < SECTORS
    np.testing.assert_allclose(
        feet.remaining.sum() + feet.vapor, feet.initial.sum(), atol=1e-18
    )
    print("Rotation, tilt, patch drying and rinse volume passed", flush=True)


def check(e, movie=False):
    from PIL import Image

    from grip_demo import encoder

    e.reset(seed=3, options={"mess": "busy", "layout": 18, "cloth": True})
    action = e.normalize(e.d.ctrl)
    tea = e.tea
    feet = tea.feet
    folder = Path("outputs/rings")
    folder.mkdir(exist_ok=True, parents=True)
    _, ctx = window(False)
    ff = None
    try:
        r = Renderer(ctx, e, (1440, 900))
        out = ctx.simple_framebuffer(r.size)
        positions = [e.d.body(c.name).xpos.copy() for c in tea.cups]
        ff = encoder(out, "Water-rings") if movie else None

        def frame():
            if ff:
                cam = Camera()
                cam.target = positions[0] - [0, 0, 0.039]
                cam.eye = cam.target + [-0.126, -0.244, 0.205]
                cam.mm = 48
                r.draw(cam, out)
                ff.stdin.write(out.read())

        def shoot(label):
            for j, name in enumerate(("wood", "stone")):
                cam = Camera()
                cam.target = positions[j] - [0, 0, 0.047]
                cam.eye = cam.target + [-0.116, -0.244, 0.205]
                cam.mm = 54
                r.draw(cam, out)
                snapshot(out, folder / f"{name}-{label}.png")
                assert ctx.error == "GL_NO_ERROR"

        for i in range(25):
            e.step(action)
            if i % 2 == 0:
                frame()
        assert len(feet.marks) == 2
        for mark, p in zip(
            sorted(feet.marks, key=lambda p: p.top), positions, strict=True
        ):
            np.testing.assert_allclose(mark.start, p[:2], atol=0.00015)
        shoot("rest")
        for i in range(48):
            for j, c in enumerate(tea.cups):
                b = e.d.body(c.name)
                b.xfrc_applied[2] = e.m.body_subtreemass[b.id] * (
                    9.81
                    + 112 * (0.183 + positions[j][2] - b.xpos[2])
                    - 19 * e.d.joint("free_" + c.name).qvel[2]
                )
            e.step(action)
            if i % 2 == 0:
                frame()
            balance(tea)
        assert len(feet.marks) == 2
        assert all(x is None for x in feet.current)
        assert all(c.volume == c.initial for c in tea.cups)
        print(
            "Water deposited (microlitres)",
            [round(float(p.water * 1e9), 2) for p in feet.marks],
            flush=True,
        )
        shoot("wet")
        saved = feet.marks
        feet.marks = []
        shoot("bare")
        feet.marks = saved
        q = e.d.qpos.copy()
        for _ in range(8):
            frame()
        for k in range(60):
            tea.dry(20)
            if k == 23:
                shoot("receding")
            frame()
        tea.dry(2400)
        for _ in range(10):
            frame()
        shoot("dry")
        for name in ("wood", "stone"):

            def image(stage, name=name):
                return np.asarray(Image.open(folder / f"{name}-{stage}.png"), dtype=int)

            bare = image("bare")
            for stage in ("wet", "dry"):
                diff = abs(image(stage) - bare).max(axis=2)
                assert (diff > 4).sum() > 500
        assert not any(p.water for p in feet.marks)
        np.testing.assert_array_equal(q, e.d.qpos)
        np.testing.assert_allclose(feet.vapor, feet.initial.sum(), atol=1e-16)
        balance(tea)
        e.reset(seed=3)
        assert not e.tea.feet.marks and not e.tea.feet.remaining.any()
    finally:
        if ff:
            ff.stdin.close()
            assert ff.wait() == 0
        ctx.release()
        glfw.terminate()


def push(e):
    from crumb_check import slide

    slide(e)
    feet = e.tea.feet
    paths = [p for p in feet.marks if p.top < 0.8]
    print(
        "Contact segments",
        len(paths),
        "swept distance",
        sum(np.linalg.norm(p.start - p.end) for p in paths),
        flush=True,
    )
    assert sum(np.linalg.norm(p.start - p.end) for p in paths) > 0.08
    assert paths[0].total > paths[-1].total
    np.testing.assert_allclose(
        feet.initial.sum(),
        feet.remaining.sum()
        + feet.vapor
        + sum(p.water for p in feet.marks)
        + feet.untracked,
        atol=1e-16,
    )
    balance(e.tea)
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1440, 900))
        out = ctx.simple_framebuffer(r.size)
        cam = Camera()
        cam.target = np.array([0.76, -0.561, 0.766])
        cam.eye = cam.target + [-0.16, -0.255, 0.349]
        cam.mm = 39
        r.draw(cam, out)
        snapshot(out, "outputs/rings/slide.png")
        assert ctx.error == "GL_NO_ERROR"
    finally:
        ctx.release()
        glfw.terminate()


def cameras():
    from PIL import Image

    from vision import VisionApartment

    for robot in ("taku", "so101", "piper"):
        with VisionApartment(robot=robot) as v:
            v.reset(seed=3, options={"mess": "busy", "layout": 18})
            e = v.env
            a = e.normalize(e.d.ctrl)
            for _ in range(18):
                e.step(a)
            cup = e.d.body("cup")
            for k in range(28):
                cup.xfrc_applied[2] = e.m.body_subtreemass[cup.id] * (
                    9.81
                    + 112 * (0.98 - cup.xpos[2])
                    - 19 * e.d.joint("free_cup").qvel[2]
                )
                e.step(a)
            wet = v.observation(None)
            assert v.observation_space.contains(wet)
            e.tea.feet.marks = []
            clear = v.observation(None)
            name = v.sensors[0]
            diff = abs(wet[name].astype(int) - clear[name].astype(int)).max(axis=2)
            print(robot, name, (diff > 4).sum(), diff.max(), flush=True)
            Image.fromarray(wet[name]).save(f"outputs/rings/{robot}.png")
            assert (diff > 4).sum() > 25
            assert v.ctx.error == "GL_NO_ERROR"


if __name__ == "__main__":
    import sys

    with Apartment(look_at_table=True) as e:
        angular(e)
        check(e, "--movie" in sys.argv)
        push(e)
    if "--cameras" in sys.argv:
        cameras()
