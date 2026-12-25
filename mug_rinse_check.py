"""Hold a mug at the jet, check water accounting and inspect it back on the table."""

import sys
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from faucet import NOZZLE, TRAVEL
from faucet_check import verify
from realtime import Apartment, Camera, Renderer, snapshot, window


def check(e, vision=None):
    folder = Path("outputs/rinsed")
    folder.mkdir(parents=True, exist_ok=True)
    e.reset(seed=3, options={"mess": "busy", "layout": 18, "serving": 0.0, "tap": 1.0})
    tea = e.tea
    c, other = tea.cups
    tap = tea.tap
    d = e.d
    j = d.joint("free_cup")
    original = j.qpos.copy()
    d.joint("mixer").qpos[0] = TRAVEL

    def hold(delta):
        j.qpos[:] = [*(NOZZLE[:2] - delta), 0.851, 1, 0, 0, 0]
        mj.mj_forward(e.m, d)
        c.pos = j.qpos[:3].copy()
        c.vel.fill(0)

    def advance(ticks):
        for _ in range(ticks):
            tap.step(e.m, d, tea)
            tea.step(d)
            verify(e)

    hold(np.array([0.96 * c.r, 0]))
    advance(22)
    direct = c.rinse.cleaned.copy()
    print("strike", tap.jet_end, tap.body, d.body("cup").id, direct.max(), flush=True)
    assert direct[:, 0, 1].max() > 0.95 and not direct[:, 64, 1].any()
    assert not c.volume and not direct[:, :, 0].any()
    hold(np.zeros(2))
    advance(75)
    print("partial", c.level, c.volume, c.clear, flush=True)
    assert c.clear == 1 and c.rinse.cleaned[17, :, 0].min() > 0.5
    assert not c.rinse.cleaned[-10:, :, 0].any()
    np.testing.assert_array_equal(c.rinse.cleaned[:, :, 1], direct[:, :, 1])
    advance(220)
    full = c.rinse.cleaned.copy()
    print(
        "full",
        c.level,
        c.volume,
        full[52, :, 0].min(),
        full[:, :, 1].mean(),
        flush=True,
    )
    assert c.volume == c.capacity and full[52, :, 0].min() > 0.75
    assert full[:, :, 1].mean() > direct[:, :, 1].mean() + 0.2
    assert not other.rinse.cleaned.any()
    assert np.all((full >= direct) & (full <= 1))
    # Isolate only the history on a fresh empty setup at the original pose.
    e.reset(seed=3, options={"mess": "busy", "layout": 18, "serving": 0.0})
    cup = e.tea.cups[0]
    assert not cup.rinse.cleaned.any()
    np.testing.assert_allclose(e.d.joint("free_cup").qpos, original)
    if vision is not None:
        from PIL import Image

        for name, history in [("before", 0), ("after", full)]:
            cup.rinse.cleaned[:] = history
            cup.rinse.version += 1
            obs = vision.observation(None)
            assert (
                vision.observation_space.contains(obs)
                and vision.ctx.error == "GL_NO_ERROR"
            )
            Image.fromarray(obs["head"]).save(folder / f"head-{name}.png")
            pixels = obs["head"].astype(int)
            if name == "before":
                initial = pixels
            else:
                delta = np.count_nonzero(abs(initial - pixels).max(axis=2) > 3)
                print("Taku changed pixels", delta, flush=True)
                assert delta > 5
        return
    _, ctx = window(False)
    try:
        r = Renderer(ctx, e, (1200, 800))
        out = ctx.simple_framebuffer(r.size)
        cam = Camera()
        b = e.d.body("cup")
        cam.eye = b.xpos + b.xmat.reshape(3, 3) @ [0.285, 0, 0.165]
        cam.target = b.xpos.copy() + [0, 0, 0.013]
        cam.mm = 59
        for label, history in [("before", 0), ("strike", direct), ("full", full)]:
            cup.rinse.cleaned[:] = history
            cup.rinse.version += 1
            r.draw(cam, out)
            assert ctx.error == "GL_NO_ERROR"
            snapshot(out, folder / f"{label}.png")
            pixels = np.frombuffer(out.read(), np.uint8).astype(int)
            if label == "before":
                initial = pixels
            else:
                count = np.count_nonzero(abs(initial - pixels) > 4)
                print(label, count, flush=True)
                assert count > 100
    finally:
        glfw.terminate()


if __name__ == "__main__":
    if "--camera" in sys.argv:
        from vision import VisionApartment

        with VisionApartment(sensors=("head",)) as vision:
            check(vision.unwrapped, vision)
        sys.exit()
    with Apartment(look_at_table=True) as env:
        check(env)
