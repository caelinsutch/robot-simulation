"""Desktop arm variants. Pinned upstream files stay unmodified."""

from pathlib import Path
from xml.etree.ElementTree import SubElement

import mujoco as mj
import numpy as np

import humanoids

ROOT = Path(__file__).resolve().parent / "assets/arms"
FILES = {
    "so101": ROOT / "robotstudio_so101/so101.xml",
    "piper": ROOT / "agilex_piper/piper.xml",
}
MODELS = ("taku", *FILES)
PLATFORMS = {**FILES, **humanoids.FILES}
ROBOTS = (*MODELS, *humanoids.FILES)
LABELS = {
    "s1": "Astribot S1",
    "so101": "SO-101",
    "piper": "AgileX PiPER",
    "taku": "Dyna Taku",
}
# Signed distance below each model origin to the bottom of its base mesh.
TABLE_HEIGHT = 0.74
BASE_OFFSET = {"so101": 0.0024, "piper": 0.0}


def prepare(robot, variant):
    if variant in humanoids.FILES:
        return humanoids.prepare(robot, variant)
    world = robot.find("worldbody")
    base = world.find("body")
    base.set("pos", f"1.115 -0.235 {TABLE_HEIGHT + BASE_OFFSET[variant]}")
    base.set("quat", "0 0 0 1")
    robot.find("option").attrib.update(timestep=".001", iterations="35")
    if variant == "so101":
        SubElement(
            SubElement(robot.getroot(), "keyframe"),
            "key",
            name="home",
            qpos="0 0 0 0 0 .85",
            ctrl="0 0 0 0 0 .85",
        )
        robot.find(".//camera[@name='wrist_cam']").set("resolution", "640 480")
    else:
        # Optional virtual camera bracket above the parallel jaws.
        SubElement(
            robot.find(".//body[@name='link6']"),
            "camera",
            name="wrist_cam",
            pos="-.074 0 .04",
            xyaxes="0 1 0 .88 0 -.48",
            resolution="640 480",
            fovy="82",
        )
    SubElement(
        world,
        "camera",
        name="bench_cam",
        pos=".32 -.92 1.28",
        xyaxes=".785 -.62 0 .303 .383 .872",
        resolution="640 480",
        fovy="49",
    )
    if robot.find("tendon") is None:
        SubElement(robot.getroot(), "tendon")


def solve(variant, cloth=False, pillow=False, flat=False, relief=0.0, radius=None):
    """Find planar waypoints on the stock arm, in its mount coordinates."""
    m = mj.MjModel.from_xml_path(str(FILES[variant]))
    d = mj.MjData(m)
    small = variant == "so101"
    axes = [1, 2, 3] if small else [1, 2, 4]
    q = np.array(
        [0.0, 0.2, 0.2, 1.0, 0.0, 0.80]
        if small
        else [0.0, 1.8, -1.2, 0.0, 1.0, 0.0, 0.034, -0.034]
    )

    def fk(x):
        d.qpos[:] = q
        d.qpos[axes] = x
        mj.mj_forward(m, d)
        pos = d.geom("fixed_jaw_sph_tip1").xpos if small else d.body("link7").xpos
        axis = d.body("gripper" if small else "link6").xmat.reshape(3, 3)[:, 2]
        return np.array([pos[0], pos[2], 0.1 * axis[0]])

    def waypoint(height):
        x = q[axes].copy()
        pitch = 0.0
        if height > 0.05:
            pitch = (
                (-0.067 if small else 0.04) if cloth else (-0.02 if small else 0.022)
            )
        # These waypoints were authored against a common 1 mm datum above
        # the tabletop. Preserve their world height as the base changes.
        target = np.array(
            [
                (0.260 if small else 0.423) if radius is None else radius,
                height + 0.001 - BASE_OFFSET[variant],
                pitch,
            ]
        )
        for _ in range(60):
            v = fk(x)
            err = target - v
            if np.linalg.norm(err) < 1.0e-6:
                break
            jac = np.column_stack(
                [(fk(x + delta) - v) / 0.0001 for delta in np.eye(3) * 0.0001]
            )
            step = jac.T @ np.linalg.solve(jac @ jac.T + 0.00001 * np.eye(3), err)
            x = np.clip(x + np.clip(step, -0.16, 0.16), *m.jnt_range[axes].T)
        if np.linalg.norm(err) > 0.003:
            raise ValueError((x, v, height))
        result = q[: m.nu].copy()
        result[axes] = x
        q[axes] = x
        return result

    if pillow:
        # Seat the SO-101's curved tip slightly deeper in the raised fold.
        pickup = (0.043 if small else 0.066) if flat else (0.079 if small else 0.081)
        return waypoint(pickup), waypoint(0.206 if flat and small else 0.169)
    if cloth:
        return waypoint((0.0036 if small else 0.001) + relief), waypoint(0.169)
    return waypoint(0.023 if small else 0.008), waypoint(0.09 if small else 0.105)


def reach(e):
    low, high = solve(e.robot)
    closed = low.copy()
    closed[-1] = 0.49 if e.robot == "so101" else 0.0
    lift = high.copy()
    lift[-1] = closed[-1]
    start = e.d.ctrl.copy()
    for stage, goal, ticks in [
        ("approach", high, 90),
        ("lower", low, 65),
        ("close", closed, 40),
        ("lift", lift, 65),
        ("lower", closed, 60),
        ("release", low, 40),
        ("retract", high, 60),
    ]:
        for tick in range(ticks):
            t = min(1.0, (tick + 1) / (0.8 * ticks))
            yield stage, start + (goal - start) * t * t * (3 - 2 * t)
        start = goal


def gather(e):
    # Keep the jaw closed during the horizontal sweep. Release near the
    # table to let the fabric settle freely without stretching it taut.
    small = e.robot == "so101"
    low, high = solve(e.robot, cloth=True, pillow=e.bench_pillow, flat=e.flat)
    low[-1] = 0.32 if small else 0.023
    high[-1] = low[-1]
    start = e.d.ctrl.copy()
    for tick in range(80):
        t = min(1.0, (tick + 1) / 64)
        yield "approach", start + (high - start) * t * t * (3 - 2 * t)
    if small and not e.bench_pillow:
        # Scripted pickup uses the settled centre of the napkin, including
        # creases. The round tip can pass beneath a high fold at a fixed height.
        nap = e.fabrics.items["napkin"]
        # Use the low pickup until the ridge exceeds the fingertip opening
        # at contact. A higher approach can miss cloth compressed by the jaws.
        height = nap.p[len(nap.p) // 2, 2] - TABLE_HEIGHT
        relief = 0.003 if height > 2 * nap.skin + 0.001 else 0.0
        low, _ = solve(e.robot, cloth=True, relief=relief)
        low[-1] = high[-1]
    closed = low.copy()
    closed[-1] = (-0.174 if e.flat else -0.162) if small else 0
    up = high.copy()
    up[-1] = closed[-1]
    across = up.copy()
    across[0] = (
        (-0.26 if e.bench_pillow else -0.31) if small else (-0.19 if e.flat else -0.165)
    )
    if e.bench_pillow:
        fraction = (0.63 if small else 0.39) if e.flat else 0.24
    else:
        fraction = 0.38 if small else 0.32
    place = closed + fraction * (up - closed)
    place[0] = across[0]
    release = place.copy()
    release[-1] = low[-1]
    retract = across.copy()
    retract[-1] = low[-1]
    start = high
    for stage, goal, ticks in [
        ("lower", low, 70),
        ("close", closed, 45),
        ("lift", up, 125 if small else 85),
        ("transfer", across, 55),
        ("lower", place, 60),
        ("release", release, 35),
        ("retract", retract, 60),
    ]:
        for tick in range(ticks):
            t = min(1.0, (tick + 1) / (0.8 * ticks))
            yield stage, start + (goal - start) * t * t * (3 - 2 * t)
        start = goal
