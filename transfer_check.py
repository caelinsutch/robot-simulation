"""Isolate reflected window and fixture light using an off-camera moving reflector."""

from itertools import product
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np
from PIL import Image

from hardwood import HALF
from realtime import Apartment, Camera, Renderer, lens, window


def trial(e, ctx):
    # Use a fixed calibration pose. Only pigment changes between captures.
    e.reset(seed=3)
    e.d.joint("object_pose").qpos[:3] = [0.88, -0.38, 0.765]
    mj.mj_forward(e.m, e.d)
    c = e.d.geom_xpos[e.block].copy()
    overview = Camera()
    overview.eye = c + [-0.19, -0.13, 0.16]
    overview.target = c + [-0.022, 0, -0.01]
    overview.mm = 34
    crop = Camera()
    crop.eye = c + [-0.083, 0, 0.19]
    crop.target = c + [-0.083, 0, -0.025]
    crop.eye[0] += 0.000001
    crop.mm = 42
    vp, _ = lens(crop.eye, crop.target, 10.125 / crop.mm, 4 / 3)
    corners = c + np.array(list(product((-1, 1), repeat=3))) * HALF
    clip = np.c_[corners, np.ones(8)] @ vp.T
    # All eight bounding-box corners project below the frame.
    assert (clip[:, 1] < -clip[:, 3]).all()
    r = Renderer(ctx, e, (960, 720))
    out = ctx.simple_framebuffer(r.size)
    dynamic = r.transfer.patches[1]
    j = next(i for i, data in enumerate(dynamic) if data[0] == e.block)
    k = next(i for i, data in enumerate(r.draws) if data[0] == e.block)
    block = r.draws[k]

    def tint(rgb):
        dynamic[j] = (*dynamic[j][:-1], rgb)
        r.draws[k] = (*block[:4], rgb, block[-1])

    def capture(cam, reuse=False):
        r.draw(cam, out, reuse_shadows=reuse)
        assert ctx.error == "GL_NO_ERROR"
        return np.frombuffer(out.read(), np.uint8).reshape(720, 960, 3)[::-1].copy()

    rows = []
    grids = []
    for rgb in (block[4], (0.0, 0.8, 1.0)):
        tint(rgb)
        overview_frame = capture(overview)
        # Unpack the +X lobe into Z, Y, X order. It sees the sun-facing
        # side of the cube and would leak below the slab without clipping.
        field = r.transfer.field.color_attachments[0].read()
        nx, ny, nz = r.transfer.grid
        tx, ty = r.transfer.tiles
        cells = np.frombuffer(field, np.float16).reshape(ty, ny, tx, nx, 4)
        grids.append(cells.transpose(0, 2, 1, 3, 4).reshape(-1, ny, nx, 4)[:nz])
        assert np.isfinite(grids[-1]).all()
        cropped = capture(crop, True)
        assert np.array_equal(cropped, capture(crop))
        assert field == r.transfer.field.color_attachments[0].read()
        rows.append(np.hstack([overview_frame, cropped]))
    x, y = np.floor(c[:2] / r.transfer.spacing + [nx / 2, ny / 2]).astype(int)
    z = int(e.m.geom("worktop").pos[2] / r.transfer.spacing)
    changed = (grids[1] != grids[0])[:, y - 2 : y + 3, x - 4 : x]
    assert not changed[:z].any()
    assert changed[z + 1 :].any()
    difference = rows[0][:, 960:].astype(float) - rows[1][:, 960:]
    gain = difference[-144:, 360:600].mean((0, 1))
    far = difference[:144, 360:600].mean((0, 1))
    print("Near and far RGB difference", gain, far, flush=True)
    assert gain[0] > 5 and gain[1] < -3 and gain[2] < -3
    assert gain[0] > 2 * abs(far[0])

    # Repeat with the directional sun removed from the transfer calculation.
    # An unlit reflector and a disabled field must both give exact matches.
    def compare(day, fixtures, sky, enabled=True):
        r.transfer.sun = False
        r.transfer.fixtures = fixtures
        r.transfer.sky = sky
        crop.daylight = overview.daylight = day
        crop.world_bounce = enabled
        frames = []
        for pigment in (block[4], (0.0, 0.8, 1.0)):
            tint(pigment)
            frame = capture(crop)
            frames.append(frame)
            if not day and fixtures and sky and enabled:
                rows.append(np.hstack([capture(overview, True), frame]))
        delta = frames[0].astype(float) - frames[1]
        if not enabled or (not fixtures and not sky):
            assert not np.any(delta)
        else:
            near = delta[-144:, 360:600].mean((0, 1))
            print("Day, fixtures, window, RGB", day, fixtures, sky, near, flush=True)
            assert near[0] > 0.1 and near[2] < -0.05
            assert near[0] > abs(delta[:144, 360:600, 0].mean())

    compare(False, 1.0, 1.0)
    compare(False, 1.0, 0.0)
    compare(True, 0.0, 1.0)
    compare(False, 0.0, 0.0)
    compare(True, 1.0, 1.0, False)
    compare(False, 1.0, 1.0, False)
    Image.fromarray(np.vstack(rows[:2])).save("outputs/Offscreen-Bounce.png")
    Image.fromarray(np.vstack(rows[2:])).save("outputs/Offscreen-Evening.png")


if __name__ == "__main__":
    Path("outputs").mkdir(exist_ok=True)
    with Apartment(look_at_table=True) as env:
        _, ctx = window(False)
        try:
            trial(env, ctx)
        finally:
            glfw.terminate()
