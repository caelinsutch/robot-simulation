"""Check the aperture and the light reaching the same floor patch at night."""

from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from realtime import Apartment, Camera, Renderer, lens, snapshot, window


def test(e, draw=True):
    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    m, d = e.m, e.d
    cube = d.joint("object_pose")
    if draw:
        folder = Path("outputs/entry")
        folder.mkdir(exist_ok=True, parents=True)
        _, ctx = window(False)
        r = Renderer(ctx, e, (1088, 612))
        out = ctx.simple_framebuffer(r.size)
        c = Camera()
        c.sensor = None
        c.daylight = False
        c.eye = np.array([2.18, 0.22, 1.36])
        c.target = np.array([3.38, 0.78, 0.44])
        c.mm = 18
        vp, _ = lens(c.eye, c.target, 10.125 / c.mm, 16 / 9)
        q = vp @ np.array([3.13, 0.68, 0.0, 1.0])
        x, y = ((q[:2] / q[3] + 1) * [544, 306]).astype(int)
        readings = []
    for tag, angle in [("shut", 0), ("open", 1.48)]:
        d.joint("entry").qpos[0] = angle
        mj.mj_forward(m, d)
        # Pass a ray through the opening against the real collision group.
        hit = np.array([-1], np.int32)
        mask = np.array([0, 0, 1, 1, 0, 1], np.uint8)
        t = mj.mj_ray(
            m,
            d,
            np.array([2.2, 0.84, 1.36]),
            np.array([1.0, 0.0, 0.0]),
            mask,
            1,
            -1,
            hit,
        )
        print(tag, t, m.geom(hit[0]).name if t >= 0 else "clear", flush=True)
        if not angle:
            assert m.geom(hit[0]).name == "entry_door"
        else:
            assert t < 0 or t > 2.4
        if draw:
            r.draw(c, out)
            snapshot(out, folder / f"evening-{tag}.png")
            rgb = np.frombuffer(out.read(), np.uint8).reshape(612, 1088, 3)
            readings.append(rgb[y - 15 : y + 15, x - 15 : x + 15].mean(axis=(0, 1)))
            print(tag, readings[-1], flush=True)
            assert ctx.error == "GL_NO_ERROR"
    if draw:
        c.eye = np.array([2.13, 0.602, 1.374])
        c.target = np.array([4.47, 0.9, 1.15])
        c.mm = 22
        c.daylight = True
        r.draw(c, out)
        snapshot(out, folder / "landing.png")
        ctx.release()
        glfw.terminate()
    # A block crosses the threshold at shoulder height, meets the print
    # and then drops onto the floor. Sample constraints without rendering.
    cube.qpos[:] = [3.28, 0.92, 1.43, 1, 0, 0, 0]
    cube.qvel[:] = [6.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    hits = set()
    xmax = 0
    for _ in range(80):
        mj.mj_step(m, d, nstep=10)
        xmax = max(xmax, cube.qpos[0])
        for contact in d.contact:
            for j, k in (contact.geom, contact.geom[::-1]):
                if j == e.block:
                    hits.add(m.geom(k).name)
    print("travel", xmax, hits, d.warning.number, flush=True)
    assert 4.67 < xmax < 4.74 and "landing_print" in hits and "apt_floor" in hits
    assert not d.warning.number.any()
    if draw:
        assert readings[1][0] > readings[0][0] + 3


if __name__ == "__main__":
    with Apartment(look_at_table=True) as e:
        test(e)
