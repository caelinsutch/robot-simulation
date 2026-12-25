"""Test a mug reflected in a spill while the mug itself is out of frame."""

from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from realtime import (
    TABLE_CORNERS,
    Apartment,
    Camera,
    Renderer,
    horizontal_camera,
    lens,
    snapshot,
    window,
)


def check(e, ctx):
    folder = Path("outputs/walnut")
    folder.mkdir(parents=True, exist_ok=True)
    e.reset(seed=3, options={"mess": "busy", "layout": 18, "cloth": True, "serving": 0})
    a = e.normalize(e.d.ctrl)
    for _ in range(12):
        e.step(a)
    r = Renderer(ctx, e, (1280, 720))
    out = ctx.simple_framebuffer(r.size)
    cam = Camera()
    j = e.d.joint("free_cup")
    x, y = j.qpos[:2]
    cam.eye = np.array([x - 0.36, y, 0.88])
    cam.target = np.array([x - 0.119, y, 0.74])
    cam.mm = 104
    vp, _ = lens(cam.eye, cam.target, 10.125 / cam.mm, 16 / 9)
    source, m = horizontal_camera(cam.eye, vp, TABLE_CORNERS)
    clip = TABLE_CORNERS @ m.T
    np.testing.assert_allclose(
        clip[:, :2] / clip[:, 3:], [[-1, -1], [-1, 1], [1, -1], [1, 1]], atol=1e-6
    )
    assert np.isclose(source[2], 0.60)

    # Even the near side of the foot must project above the crop.
    near = vp @ [x - 0.047, y, 0.739, 1.0]
    assert near[1] > near[3]

    def frame(name):
        r.draw(cam, out)
        snapshot(out, folder / f"{name}.png")
        assert ctx.error == "GL_NO_ERROR"
        return np.frombuffer(out.read(), np.uint8).reshape(720, 1280, 3).astype(float)

    frame("dry")
    point = cam.target.copy()
    e.tea.tap.emitted += 0.000010
    e.tea.deposit(point, 0.000010, clear=True)
    for _ in range(48):
        e.tea.step(e.d)
    print(e.tea.clear_pools, flush=True)

    # Sample the actual first reflected hit along the ray through the
    # centre of the water patch. Alpha is the hit's world-space height.
    def hit_height():
        width, rows = r.walnut.size
        u, v = ((point[:2] - TABLE_CORNERS[0, :2]) * 800).astype(int)
        return np.frombuffer(r.walnut.read(), np.float16).reshape(rows, width, 4)[
            v, u, 3
        ]

    wet = frame("wet")
    before = hit_height()
    assert 0.745 < before < 0.84
    j.qpos[:2] += [0.04, 0.12]
    mj.mj_forward(e.m, e.d)
    # Keep water and light fixed between the two exposures.
    moved = frame("moved")
    after = hit_height()
    print("Reflected hit height, m", before, after, flush=True)
    assert after > 0.84
    delta = np.abs(wet - moved)[300:420, 540:740].mean()
    print("Mean center pixel change", delta, flush=True)
    assert delta > 10
    cam.mm = 48
    j.qpos[:2] = x, y
    mj.mj_forward(e.m, e.d)
    cam.eye = np.array([x - 0.42, y - 0.13, 0.846])
    cam.target = np.array([x - 0.041, y, 0.765])
    frame("wide")


if __name__ == "__main__":
    with Apartment(look_at_table=True) as e:
        _, ctx = window(False)
        try:
            check(e, ctx)
        finally:
            ctx.release()
            glfw.terminate()
