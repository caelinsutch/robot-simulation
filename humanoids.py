"""Apartment adapters for unmodified manufacturer MJCF sources."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "assets/humanoids"
FILES = {
    "s1": ROOT / "astribot/astribot_s1/model/mjcf/robot/s1.xml",
}
SENSORS = {
    "s1": {"head": "head_rgbd", "wrist": "right_wrist_rgbd", "left": "left_wrist_rgbd"},
}


def numbers(values):
    return " ".join(map(str, values))


def prepare(robot, variant):
    root = robot.getroot()
    body = root.find("worldbody/body")
    folder = FILES[variant].parent
    root.find("compiler").attrib.pop("meshdir")
    root.find("option").attrib.pop("viscosity")
    for parent in (root, body):
        for include in parent.findall("include"):
            parent.remove(include)
            parent.extend(ET.parse(folder / include.get("file")).getroot())
    body.set("pos", ".135 -.096 .095")
    # Turn the optical frame by 180 degrees about its viewing axis.
    cam = body.find(".//camera[@name='head_rgbd']")
    w, x, y, z = np.fromstring(cam.get("quat"), sep=" ")
    cam.set("quat", numbers([-z, y, -x, w]))
    for g in body.iter("geom"):
        if g.get("mesh") and g.get("contype") == "0" or g.get("class") == "visual":
            g.set("group", "2")
        else:
            g.set("group", "3")
    # S1 ships contact primitives on rollers and jaws only. Give the
    # other housings convex room contacts without changing their mass.
    for link in body.iter("body"):
        for geom in link.findall("geom"):
            mesh = geom.get("mesh", "")
            if mesh.startswith(
                (
                    "astribot_arm_",
                    "astribot_head_",
                    "astribot_torso_",
                    "gripper_base",
                )
            ):
                pose = {
                    k: v
                    for k, v in geom.attrib.items()
                    if k in ("pos", "quat", "euler")
                }
                ET.SubElement(
                    link,
                    "geom",
                    type="mesh",
                    mesh=mesh,
                    group="3",
                    density="0",
                    contype="256",
                    conaffinity="0",
                    **pose,
                )
    for a in root.findall("actuator/velocity"):
        a.attrib.update(ctrlrange="-7 7", ctrllimited="true")
    posture = {}
    for i, x in enumerate([0.42, -0.84, 0.42, 0], 1):
        posture[f"astribot_torso_joint_{i}"] = x
    posture["astribot_head_joint_2"] = 0.94
    for side, sign in (("left", -1), ("right", 1)):
        for i, x in enumerate([sign * 0.78, -0.39, 0, 1.2, 0, 0, 0], 1):
            posture[f"astribot_arm_{side}_joint_{i}"] = x
    q = [0.135, -0.096, 0.095, 1, 0, 0, 0] + [
        posture.get(j.get("name"), 0) for j in body.iter("joint")
    ]
    controls = [posture.get(a.get("joint"), 0) for a in root.findall("actuator/*")]
    ET.SubElement(
        ET.SubElement(root, "keyframe"),
        "key",
        name="home",
        qpos=numbers(q),
        ctrl=numbers(controls),
    )
    for cam in body.iter("camera"):
        cam.set("resolution", "640 480")
    # Keep robot-specific friction, limits and inertial defaults off room objects.
    defaults = root.find("default")
    root.remove(defaults)
    defaults.set("class", "platform")
    ET.SubElement(root, "default").append(defaults)
    body.set("childclass", "platform")
    if root.find("tendon") is None:
        ET.SubElement(root, "tendon")
    root.find("option").set("integrator", "implicitfast")


def gesture(env):
    """Inspect the work surface, extend the right arm and return to rest."""
    start = env.m.key("home").ctrl.copy()
    target = start.copy()
    goals = {
        "astribot_arm_right_joint_1": 1.16,
        "astribot_arm_right_joint_4": 0.93,
        "astribot_head_joint_1": -0.22,
    }
    for name, value in goals.items():
        target[env.m.actuator(name).id] = value
    for tick in range(125):
        blend = np.clip(min(tick, 124 - tick) / 48, 0, 1)
        ctrl = start + (target - start) * blend**2 * (3 - 2 * blend)
        ctrl[env.m.actuator("astribot_gripper_right_joint_L1").id] = 86 * np.clip(
            (min(tick, 124 - tick) - 34) / 19, 0, 1
        )
        yield env.normalize(ctrl)
