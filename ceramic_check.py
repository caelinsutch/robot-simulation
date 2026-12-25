"""Test real MuJoCo contacts on open tableware. Distances in metres."""

import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

import glfw
import mujoco as mj
import numpy as np

from ceramic_contact import install
from grip_demo import encoder
from realtime import Apartment, Camera, Renderer, snapshot, window


def fixture(name, radius=None):
    scene = ET.fromstring("""<mujoco>
        <option timestep=".001" integrator="implicitfast" cone="elliptic"/>
        <asset/>
        <worldbody>
        <geom type="plane" size="1 1 .01"/>
        <body mocap="true" name="pin">
          <geom name="pin" type="capsule" size=".006 .068" quat="1 0 1 0"/>
        </body>
        </worldbody></mujoco>""")
    b = ET.SubElement(scene.find("worldbody"), "body", name=name)
    ET.SubElement(b, "freejoint")
    install(b, scene.find("asset"), radius)
    m = mj.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))
    return m, mj.MjData(m)


def handle_lift(name, r):
    m, d = fixture(name, r)
    z = 1.04 * r
    d.qpos[2] = z
    # Test the opening halfway down the mug, including the boundaries
    # between convex sections. The pin extends above the lip.
    d.mocap_quat[0] = [np.sqrt(0.5), 0, -np.sqrt(0.5), 0]
    for angle in np.arange(64) * np.pi / 32:
        for offset, hit in ((-0.0012, False), (0.0006, True)):
            q = 0.893 * r - 0.006 + offset
            d.mocap_pos[0] = [q * np.cos(angle), q * np.sin(angle), z + 0.068]
            mj.mj_forward(m, d)
            assert any(m.geom("pin").id in c.geom for c in d.contact) == hit, (
                name,
                angle,
                offset,
            )
    d.mocap_quat[0] = [1, 0, 0, 0]
    # Pass a 12 mm pin through the loop, then lift with gravity enabled.
    for x in np.linspace(-0.10, 0, 35):
        d.mocap_pos[0] = [x, -1.24 * r, z]
        mj.mj_forward(m, d)
        assert all(m.geom("pin").id not in c.geom for c in d.contact)
    for k in range(1150):
        t = min(1, k / 750)
        d.mocap_pos[0, 2] = z + 0.14 * t * t * (3 - 2 * t)
        mj.mj_step(m, d)
    touching = [m.geom(g).name for c in d.contact for g in c.geom]
    print(name, "lift mm", round((d.qpos[2] - z) * 1000, 2), touching[:4], flush=True)
    assert d.qpos[2] - z > 0.065 and not d.warning.number.any()
    assert touching and all(
        g == "pin" or g.startswith(name + "_handle") for g in touching
    )


def rim():
    m, d = fixture("plate0")
    d.qpos[2] = 0.1
    # Turn the pin upright and sample the entire circumference including
    # sector boundaries. Its lower tip sits 0.5 mm below the highest glaze.
    d.mocap_quat[0] = [np.sqrt(0.5), 0, -np.sqrt(0.5), 0]
    for angle in np.arange(96) * np.pi / 48:
        for radius, hit in ((0.110, True), (0.122, False), (0.070, False)):
            d.mocap_pos[0] = [
                radius * np.cos(angle),
                radius * np.sin(angle),
                0.1 + 0.016 + 0.074,
            ]
            mj.mj_forward(m, d)
            contacts = [c for c in d.contact if m.geom("pin").id in c.geom]
            assert bool(contacts) == hit, (angle, radius)
            if hit:
                assert all(-0.001 < c.dist <= 0 for c in contacts)
    print("Plate rim, well and exterior passed at 96 angles", flush=True)


def drop(e, r=None):
    e.reset(seed=3, options={"serving": 0})
    d, m = e.d, e.m
    cup = e.tea.cups[0]
    anchor = d.body("cup").xpos.copy()
    d.joint("object_pose").qpos[:] = [*anchor[:2], anchor[2] + 0.133, 1, 0, 0, 0]
    mj.mj_forward(m, d)
    if r:
        out = r.ctx.simple_framebuffer(r.size)
        c = Camera()
        c.target = anchor + [0, 0, 0.057]
        c.eye = c.target + [-0.125, -0.215, 0.345]
        c.mm = 38
    # Resolve the free fall and impact at 200 Hz for 8x slow motion.
    # Use the normal control loop once the cube is resting.
    ff = encoder(r, "contact/MugDrop") if r else None
    try:
        for k in range(80):
            if r:
                r.draw(c, out)
                ff.stdin.write(out.read())
                if k in (0, 28, 79):
                    snapshot(out, f"outputs/contact/drop-{k}.png")
                assert r.ctx.error == "GL_NO_ERROR"
            mj.mj_step(m, d, nstep=5)
            mj.mj_forward(m, d)
            if (k + 1) % 4 == 0:
                e.tea.step(d)
                e.fabrics.step(d)
    finally:
        if ff:
            ff.stdin.close()
            assert ff.wait() == 0
    action = e.normalize(d.ctrl)
    for _ in range(15):
        e.step(action)
    center = (d.geom_xpos[e.block] - d.body("cup").xpos) @ d.body("cup").xmat.reshape(
        3, 3
    )
    print("Cube centre relative to mug, mm", center * 1000, flush=True)
    assert abs(center[2] - (0.025 - 0.795 * cup.r)) < 0.001
    assert any(set(c.geom) == {e.block, m.geom("cup_base_0").id} for c in d.contact)
    assert not d.warning.number.any()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--views", action="store_true")
    args = parser.parse_args()
    rim()
    handle_lift("cup", 0.046)
    handle_lift("counter_cup", 0.044)
    with Apartment(look_at_table=True) as env:
        if args.views:
            Path("outputs/contact").mkdir(parents=True, exist_ok=True)
            _, ctx = window(False)
            try:
                drop(env, Renderer(ctx, env, (1600, 1000)))
            finally:
                ctx.release()
                glfw.terminate()
        else:
            drop(env)
