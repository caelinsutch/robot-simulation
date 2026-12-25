"""Compose a single MJCF. Write alongside the original to preserve mesh paths."""

import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj

ROOT = Path(__file__).resolve().parent
TAKU = ROOT / "vendor/dyna_taku/taku.xml"


def assemble(source=TAKU, detailed=False, bench_pillow=False):
    source = Path(source).resolve()
    robot = ET.parse(source)
    from arms import PLATFORMS, prepare

    for variant, path in PLATFORMS.items():
        if source == path:
            prepare(robot, variant)
    room = ET.parse(ROOT / "apartment.xml")
    from room import furnish, live

    furnish(room)
    extra = []
    if detailed:
        # Resolve flat contacts on the rounded convex block as a patch.
        option = robot.find("option")
        flags = option.find("flag")
        if flags is None:
            flags = ET.SubElement(option, "flag")
        flags.set("multiccd", "enable")
        extra = live(room, robot.find("tendon"), bench_pillow)
        contact = robot.find("contact")
        if contact is None:
            contact = ET.SubElement(robot.getroot(), "contact")
        from traction import install

        install(room, contact)
        for k in range(3 + bench_pillow):
            for i in range(8):
                for j in range(i):
                    ET.SubElement(
                        contact, "exclude", body1=f"stuff{k}_{i}", body2=f"stuff{k}_{j}"
                    )
    if source == PLATFORMS["s1"]:
        for geom in room.findall("worldbody//geom"):
            if int(geom.get("conaffinity", "1")) & 1:
                geom.set("conaffinity", str(int(geom.get("conaffinity", "1")) | 256))
    for name in ("visual", "statistic", "asset", "worldbody"):
        src = room.find(name)
        dest = robot.find(name)
        if dest is None:
            robot.getroot().append(src)
        else:
            dest.attrib.update(src.attrib)
            dest.extend(src)
    # Keep the cube immediately after the original robot state. Physics-only
    # export mode retains the original 47 generalized positions.
    q_extra = "".join(" 0" if p is None else " " + p + " 1 0 0 0" for p in extra)
    v_extra = " 0" * sum(1 if p is None else 6 for p in extra)
    for key in robot.findall("keyframe/key"):
        if "qpos" in key.attrib:
            key.set("qpos", key.get("qpos") + " .68 -.28 .766 1 0 0 0" + q_extra)
        if "qvel" in key.attrib:
            key.set("qvel", key.get("qvel") + " 0 0 0 0 0 0" + v_extra)
    with tempfile.NamedTemporaryFile(
        dir=source.parent, suffix=".xml", delete=False
    ) as f:
        out = Path(f.name)
    robot.write(out, encoding="utf-8")
    return out


def load(source=TAKU, detailed=True, bench_pillow=False):
    path = assemble(source, detailed, bench_pillow)
    try:
        return mj.MjModel.from_xml_path(str(path))
    finally:
        path.unlink()


if __name__ == "__main__":
    print(assemble())
