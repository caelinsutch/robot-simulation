"""Grazing highlights, the cut edge, and a robot observation at the sink."""

import sys
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from fruit import scan
from realtime import (
    STONE_CORNERS,
    Apartment,
    Camera,
    Renderer,
    horizontal_camera,
    lens,
    snapshot,
    window,
)


def run(e, ctx, label):
    folder = Path("outputs/stone")
    folder.mkdir(exist_ok=True, parents=True)
    e.reset(seed=3, options={"mess": "busy", "layout": 18, "serving": 0})
    action = e.normalize(e.d.ctrl)
    for _ in range(10):
        e.step(action)
    d = e.d
    j = d.joint("free_counter_cup")
    j.qpos[:] = [0.83, 2.439, 0.986, 1, 0, 0, 0]
    mj.mj_forward(e.m, d)

    b = d.body("lemon.001")
    peel = scan("lemon.001")[0] @ b.xmat.reshape(3, 3).T + b.xpos
    print("Peel clearance mm", (peel[:, 2].min() - 0.94) * 1000, flush=True)
    assert abs(peel[:, 2].min() - 0.94) < 0.0001
    r = Renderer(ctx, e, (1280, 800))
    out = ctx.simple_framebuffer(r.size)
    c = Camera()

    def frame(name, eye, target, mm):
        c.eye = np.array(eye)
        c.target = np.array(target)
        c.mm = mm
        r.draw(c, out)
        snapshot(out, folder / f"{label}-{name}.png")
        assert ctx.error == "GL_NO_ERROR"
        return np.frombuffer(out.read(), np.uint8).reshape(800, 1280, 3).astype(float)

    frame("wide", (0.08, 1.32, 1.64), (0.72, 2.53, 0.96), 31)
    frame("edge", (0.59, 2.054, 1.042), (0.742, 2.263, 0.938), 52)
    low = [(0.83, 1.92, 1.075), (0.83, 2.29, 0.94), 58]
    eye, target, mm = low
    vp, _ = lens(np.array(eye), target, 10.125 / mm, 1.6)
    source, mirror = horizontal_camera(np.array(eye), vp, STONE_CORNERS)
    assert np.isclose(source[2], 0.805)
    clip = STONE_CORNERS @ mirror.T
    np.testing.assert_allclose(
        clip[:, :2] / clip[:, 3:], [[-1, -1], [-1, 1], [1, -1], [1, 1]], atol=1e-6
    )
    frame("dry", *low)
    e.tea.tap.emitted += 0.000019
    e.tea.deposit(np.array(target), 0.000019, clear=True)
    for _ in range(60):
        e.tea.step(d)
    wet = frame("wet", *low)

    def center():
        w, h = r.stone.size
        image = np.frombuffer(r.stone.read(), np.float16).reshape(h, w, 4)
        pixel = mirror @ np.r_[target, 1.0]
        x, y = np.rint((pixel[:2] / pixel[3] + 1) * [w / 2, h / 2]).astype(int)
        return image[y, x].copy()

    start = center()
    j.qpos[0] += 0.32
    mj.mj_forward(e.m, d)
    moved = frame("moved", *low)
    print("Reflection", start, center(), flush=True)
    delta = abs(wet - moved)[360:440, 570:710].mean()
    assert 0.945 < start[3] < 1.04 and center()[3] > 1.08
    assert delta > 1.8
    print("Patch change", delta, flush=True)
    j.qpos[0] -= 0.32
    mj.mj_forward(e.m, d)
    side = [(0.99, 1.74, 1.035), (0.83, 2.37, 0.965), 52]
    frame("side", *side)
    c.daylight = False
    c.task_lights = True
    on = frame("lit", *side)
    c.task_lights = False
    off = frame("unlit", *side)
    assert abs(on - off).mean() > 1
    c = Camera()
    d.qpos[:7] = [0.83, 1.57, 0, 0.70710678, 0, 0, 0.70710678]
    d.joint("head_yaw_joint").qpos[0] = 0
    d.joint("head_pitch_joint").qpos[0] = 0.26
    mj.mj_forward(e.m, d)
    c.sensor = "head"
    head = ctx.simple_framebuffer((640, 360))
    r.draw(c, head)
    snapshot(head, folder / f"{label}-head.png")
    assert ctx.error == "GL_NO_ERROR"


if __name__ == "__main__":
    with Apartment(look_at_table=True) as e:
        _, ctx = window(False)
        try:
            run(e, ctx, sys.argv[1] if len(sys.argv) > 1 else "after")
        finally:
            ctx.release()
            glfw.terminate()
