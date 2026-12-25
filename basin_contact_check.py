"""Compare the collision shell with the steel pressing and probe each opening."""

from xml.etree.ElementTree import Element, SubElement, tostring

import mujoco as mj
import numpy as np

from furnishing import sink
from steel_sink import ORIGIN, SLOTS, bowl


def check():
    root = Element("mujoco")
    SubElement(root, "option", timestep=".001")
    assets = SubElement(root, "asset")
    w = SubElement(root, "worldbody")
    sink(w, assets)
    for g in w.findall("geom"):
        g.set("rgba", "1 1 1 1")  # mj_ray ignores invisible geometry
    probe = SubElement(w, "body", pos=".23 2.53 .775")
    SubElement(probe, "freejoint")
    SubElement(
        probe,
        "geom",
        type="sphere",
        size=".001",
        mass=".00004",
        group="2",
        solref=".003 1",
    )
    m = mj.MjModel.from_xml_string(tostring(root, encoding="unicode"))
    d = mj.MjData(m)
    mj.mj_forward(m, d)

    def ray(p, u):
        return 1000 * mj.mj_ray(
            m,
            d,
            p,
            np.array(u, float),
            np.array([0, 0, 0, 1, 0, 0], np.uint8),
            1,
            -1,
            np.empty(1, np.int32),
        )

    rows = bowl()[0].reshape(-1, 224, 8)[:, :, :3]
    gaps = []
    for row in rows[22:39]:
        for q in range(4):
            side = row[q * 56 + 40]
            normal = np.zeros(3)
            normal[:2] = [-np.sin(q * np.pi / 2), np.cos(q * np.pi / 2)]
            gaps.append(ray(side - 0.06 * normal, normal) - 60)
            for pt in row[q * 56 + 1 : q * 56 + 24]:
                delta = pt - ORIGIN
                u = np.r_[np.sign(delta[:2]) * [1, 1], 0.0] / np.sqrt(2)
                gaps.append(ray(pt - 0.045 * u, u) - 45)
    print("wall and cove errors mm", np.percentile(np.abs(gaps), [50, 95, 100]))
    assert np.max(np.abs(gaps)) < 0.8
    heights = []
    drops = []
    for i in range(2 * SLOTS):
        a = i * np.pi / SLOTS
        p = ORIGIN + [0.024 * np.cos(a), 0.024 * np.sin(a), 0.014]
        heights.append(14 - ray(p, [0, 0, -1]))
        mj.mj_resetData(m, d)
        d.qpos[:3] = p
        mj.mj_step(m, d, nstep=350)
        drops.append((d.qpos[2] - ORIGIN[2]) * 1000)
    print("probe centers mm", np.array(drops).reshape(-1, 2).mean(axis=0))
    assert np.max(drops[::2]) < -10
    assert np.allclose(drops[1::2], 2.5, atol=0.05)
    assert np.max(heights[::2]) < -20
    assert np.allclose(heights[1::2], 1.5, atol=0.01)
    print("slot and bridge heights mm", np.array(heights).reshape(-1, 2).mean(axis=0))


def slide():
    from pathlib import Path

    import glfw

    from realtime import Apartment, Camera, Renderer, snapshot, window

    with Apartment(look_at_table=True) as e:
        e.reset(seed=3, options={"mess": "busy", "layout": 18})
        m, d = e.m, e.d
        j = d.joint("free_plate4")
        j.qpos[:] = [0.412, 2.576, 0.798, 1, 0, 0, 0]
        j.qvel[:] = [0.48, 0.41, 0, 0, 0, 0]
        mj.mj_forward(m, d)
        action = e.normalize(d.ctrl)
        touched = set()
        for _ in range(30):
            e.step(action)
            for c in d.contact:
                if m.body("plate4").id in m.geom_bodyid[c.geom]:
                    touched.update(
                        m.geom(g).name for g in c.geom if m.geom_bodyid[g] == 0
                    )
        print(
            "plate contacts",
            touched,
            "final pose",
            j.qpos,
            "velocity",
            j.qvel,
            flush=True,
        )
        _, ctx = window(False)
        try:
            r = Renderer(ctx, e, (1440, 960))
            out = ctx.simple_framebuffer(r.size)
            cam = Camera()
            cam.eye = np.array([0.12, 2.30, 1.235])
            cam.target = np.array([0.365, 2.57, 0.79])
            cam.mm = 46
            r.draw(cam, out)
            folder = Path("outputs/steel")
            folder.mkdir(exist_ok=True, parents=True)
            snapshot(out, folder / "slide.png")
            assert ctx.error == "GL_NO_ERROR"
        finally:
            ctx.release()
            glfw.terminate()
        assert any(name.startswith("basin_press_") for name in touched)
        assert "basin_right" in touched
        assert abs(j.qpos[2] - 0.7679) < 0.001
        assert np.linalg.norm(j.qvel[:3]) < 0.005


if __name__ == "__main__":
    import sys

    check()
    if "--slide" in sys.argv:
        slide()
