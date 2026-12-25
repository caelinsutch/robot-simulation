"""Drop the production tabletop filling onto the worktop without a gripper."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from arms import FILES
from assemble import assemble


def fixture():
    # Extract the bench geometry, its actual solver options and the complete
    # network of filling joints. Keep unrelated room contacts out of the trace.
    path = assemble(FILES["so101"], detailed=True, bench_pillow=True)
    try:
        scene = ET.parse(path)
    finally:
        path.unlink()
    xml = ET.Element("mujoco")
    xml.append(scene.find("option"))
    assets = ET.SubElement(xml, "asset")
    assets.extend(
        g
        for g in scene.findall("asset/mesh")
        if g.get("name", "").startswith("stuff3_")
    )
    w = ET.SubElement(xml, "worldbody")
    w.append(scene.find("worldbody/geom[@name='worktop']"))
    w.append(scene.find("worldbody/body[@name='pillow3']"))
    tendons = ET.SubElement(xml, "tendon")
    tendons.extend(
        t
        for t in scene.findall("tendon/fixed")
        if t.find("joint").get("joint").startswith("stuff3_")
    )
    contact = ET.SubElement(xml, "contact")
    contact.extend(
        c
        for c in scene.findall("contact/exclude")
        if c.get("body1", "").startswith("stuff3_")
    )
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


def drop(m, axis, angle):
    d = mj.MjData(m)
    d.qpos[:2] = m.geom("worktop").pos[:2]
    a = np.deg2rad(angle) / 2
    d.qpos[3] = np.cos(a)
    d.qpos[4 + axis] = np.sin(a)
    mj.mj_forward(m, d)
    ids = np.array([m.body(f"stuff3_{i}").geomadr[0] for i in range(8)])

    def bottom():
        z = d.geom_xpos[ids, 2]
        up = d.geom_xmat[ids, 6:9]
        if m.geom_type[ids[0]] == mj.mjtGeom.mjGEOM_BOX:
            return (z - (abs(up) * m.geom_size[ids]).sum(1)).min()
        return min(
            h + (m.mesh_vert[start : start + n] @ normal).min()
            for h, normal, start, n in zip(
                z,
                up,
                m.mesh_vertadr[m.geom_dataid[ids]],
                m.mesh_vertnum[m.geom_dataid[ids]],
                strict=True,
            )
        )

    d.qpos[2] += 0.74 + 0.08 - bottom()
    trace = []
    for _ in range(600):
        mj.mj_step(m, d, nstep=5)
        trace.append(
            (bottom() - 0.74, np.rad2deg(np.arccos(np.clip(abs(d.xmat[1, 8]), 0, 1))))
        )
    trace = np.array(trace)
    assert not d.warning.number.any() and np.isfinite(trace).all()
    print(
        "xy"[axis],
        angle,
        "final tilt (deg)",
        round(trace[-1, 1], 2),
        "peak penetration (mm)",
        round(-1000 * trace[:, 0].min(), 2),
        "final clearance (mm)",
        round(1000 * trace[-1, 0], 2),
        flush=True,
    )
    return trace


if __name__ == "__main__":
    m = fixture()
    assert m.nv == 30 and m.ntendon == 44 and m.nexclude == 28
    assert np.isclose(m.body_subtreemass[1], 0.090)
    for axis in range(2):
        for angle in (0, 45, 75, 85, 88):
            trace = drop(m, axis, angle)
            assert trace[:, 0].min() > -0.008, "Excessive worktop penetration"
            assert abs(trace[-1, 0]) < 0.001
            assert trace[399, 1] < 5 and trace[-1, 1] < 5, "Filling remained balanced on edge"
            assert np.ptp(trace[-100:, 1]) < 0.25, "Still rocking after three seconds"
