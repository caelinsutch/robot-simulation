"""Arrange loose sofa textiles on reset, independently of the kitchen RNG."""

from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np

BANK = Path(__file__).parent / "assets/throw_drapes.npz"


@lru_cache(maxsize=1)
def drapes():
    with np.load(BANK) as f:
        return f["slight"], f["busy"]


def throw_index(seed, count):
    """Visit every drape once per shuffled cycle without a boundary repeat."""
    cycle, index = divmod(seed, count)

    def order(k):
        return np.random.default_rng([k, count, 2913]).permutation(count)

    choices = order(cycle)
    # Swap only the first two positions. The preceding cycle's final
    # element is therefore independent of any earlier swaps.
    if cycle and index < 2 and choices[0] == order(cycle - 1)[-1]:
        index = 1 - index
    return choices[index]


def scatter(e, level, seed):
    f = e.fabrics.items
    busy = level == "busy"
    rng = np.random.default_rng([seed, 2913])
    u = rng.uniform
    t = f["throw"]
    bank = drapes()[int(busy)]
    # Advance the existing pillow/offset stream by the old layout draw.
    rng.integers(9 if busy else 6)
    t.p[:] = bank[throw_index(seed, len(bank))]
    ymin, ymax = t.p[:, 1].min(), t.p[:, 1].max()
    # Keep the hanging panel between the left and centre pillows.
    t.p[:, 1] += u(max(-0.048, -1.048 - ymin), min(0.05, 0.096 - ymax))
    t.prev[:] = t.p
    t.fringe.reset(t.p)
    spread = 1.0 if busy else 0.41
    fallen = np.random.default_rng([seed, 1180]).integers(3) if busy else -1
    # Constrain the transformed covers themselves, since the left and right
    # arm caps are much closer than their centres suggest.
    for k in (0, 1, 2):
        p = f[f"pillow{k}"]
        j = e.d.joint("free_" + p.name)
        roll = u(-0.13, 0.13) if k < 2 else u(-0.20, 0.20)
        if busy and k == 2 and rng.random() < 0.52:
            roll = u(1.47, 1.67)
        pitch = u(-0.11, 0.18)
        if k < 2 and k == fallen:
            pitch = -np.pi / 2 + u(-0.06, 0.06)
            roll *= 0.30
        yaw = u(-0.29, 0.29)
        if abs(pitch) > 1:
            yaw *= 0.42
        angles = np.array([roll, pitch, yaw]) * spread
        left, right = ((-1.573, -1.058), (0.112, 0.569), (0.596, 1.073))[k]
        q = np.empty(4)
        mat = np.empty(9)
        for scale in (1.0, 0.5, 0.0):
            mj.mju_euler2Quat(q, angles * [scale, 1, scale], "xyz")
            mj.mju_quat2Mat(mat, q)
            shape = p.rest @ mat.reshape(3, 3).T
            if np.ptp(shape[:, 1]) <= right - left:
                break
        lower = left - shape[:, 1].min()
        upper = right - shape[:, 1].max()
        assert lower <= upper, (k, lower, upper)
        y = np.clip(e.m.body_pos[p.body, 1] + u(-0.082, 0.082) * spread, lower, upper)
        z = 0.5515 - shape[:, 2].min()
        # Stepped front envelope of the four backrest spring rows.
        back = -2.875 - 0.16 * (shape[:, 2] + z - 0.065 - 0.747)
        x = max(
            float(np.max(back - shape[:, 0])) + 0.004,
            e.m.body_pos[p.body, 0] + spread * u(-0.006, 0.127),
        )
        j.qpos[:] = [x, y, z, *q]
        p.p[:] = shape + j.qpos[:3]
        p.prev[:] = p.p


@lru_cache(maxsize=1)
def sofa_model():
    """Isolate the room's foam and loose pillows for reset-time settling."""
    import xml.etree.ElementTree as ET

    from assemble import assemble

    path = assemble(detailed=True)
    try:
        room = ET.parse(path)
    finally:
        path.unlink()
    xml = ET.Element("mujoco")
    xml.append(room.find("option"))
    assets = ET.SubElement(xml, "asset")
    assets.extend(
        g for g in room.findall("asset/mesh") if g.get("name", "").startswith("stuff")
    )
    world = ET.SubElement(xml, "worldbody")
    for g in room.findall("worldbody/geom"):
        if g.get("name", "").startswith("sofa_"):
            world.append(g)
    world.extend(
        b
        for b in room.findall("worldbody/body")
        if b.get("name", "").startswith(("seat", "back", "pillow"))
    )
    for b in world.iter("body"):
        for g in b.findall("geom"):
            if g.get("mesh") and not g.get("mesh").startswith("stuff"):
                b.remove(g)
    tendons = ET.SubElement(xml, "tendon")
    tendons.extend(
        t
        for t in room.findall("tendon/fixed")
        if t.find("joint").get("joint").startswith(("seat", "back", "stuff"))
    )
    contact = ET.SubElement(xml, "contact")
    contact.extend(
        c
        for c in room.findall("contact/exclude")
        if c.get("body1", "").startswith("stuff")
    )
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


@lru_cache(maxsize=64)
def rested(poses, load):
    m = sofa_model()
    d = mj.MjData(m)
    for k, pose in enumerate(poses):
        d.joint(f"free_pillow{k}").qpos[:] = pose
    start = m.joint("seat0_0_0").dofadr[0]
    d.qfrc_applied[start : start + 60] = load
    for i in range(20):
        mj.mj_step(m, d, nstep=100)
        if np.max(abs(d.qvel)) < 0.01:
            break
    return d.qpos.copy()


def settle(e):
    m = sofa_model()
    poses = tuple(tuple(e.d.joint(f"free_pillow{k}").qpos) for k in range(3))
    load, _ = e.fabrics.seat_load(np.zeros(60))
    state = rested(poses, tuple(load))
    for i in range(m.njnt):
        j = e.d.joint(m.joint(i).name)
        start = m.jnt_qposadr[i]
        j.qpos[:] = state[start : start + len(j.qpos)]

    # The isolated model uses relaxed stiffness. Match its internal
    # stress in the live Maxwell branches at the instant of transfer.
    u = e.upholstery
    u.history[:] = e.d.qpos[u.positions]


def fit_covers(e):
    """Project the cloth onto the loaded filling and the deflected seat."""
    f = e.fabrics
    boxes, extent = f.bounds(e.d)
    for k in range(3):
        p = f.items[f"pillow{k}"]
        p.p[:] = p.rest @ e.d.xmat[p.body].reshape(3, 3).T + e.d.xpos[p.body]
        p.prev[:] = p.p
        p.sleep = None
        for _ in range(15):
            p.step(e.d, boxes, extent, f.body, f.planes)
            if p.sleep is not None:
                break
        p.prev[:] = p.p

    t = f.items["throw"]
    t.sleep = None
    for _ in range(8):
        t.step(e.d, boxes, extent, f.body, f.planes)
        if t.sleep is not None:
            break
    t.prev[:] = t.p
    t.fringe.reset(t.p)
    # Leave an initial pressure print when the throw or pillows are lifted.
    # Only the fabric pile ages here. Both spring branches already match qpos.
    e.upholstery.advance(e.d, t.p, 2.0)
