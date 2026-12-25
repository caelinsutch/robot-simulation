"""Compare identical robot poses with and without the local finger field."""

from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from arms import solve
from hand_light import fingers
from realtime import Camera, snapshot
from robot import Taku
from vision import VisionApartment

OUT = Path("outputs/hand-light")


def pose(e, high, clearance=0.0):
    d, m = e.d, e.m
    if e.robot == "taku":
        r = Taku(m)
        d.qpos[m.jnt_qposadr[m.actuator_trnid[8:12, 0]]] = [0.02, 0.8, -0.36, 0.22]
        d.joint("right_gripper_front_joint").qpos[0] = -0.021
        d.joint("right_gripper_rear_joint").qpos[0] = 0.021
        c, s = np.cos(-0.72), np.sin(-0.72)
        rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        target = [0.7, -0.291, 0.856 if high else 0.744 + clearance]
        d.qpos[r.q] = r.solve(d, [-0.7, -0.4, 0, -1.4, 0, 0.8, 0], target, rot)
    else:
        q = solve(e.robot, cloth=True, relief=clearance)[int(high)]
        d.qpos[: len(q)] = q
        if e.robot == "so101":
            d.qpos[5] = 0.32
        else:
            d.qpos[6:8] = [0.018, -0.018]
    mj.mj_forward(m, d)
    return d.geom_xpos[e.fabrics.pinch.tips[0]].mean(0)


def approach(e, ids):
    # Measure the gap over the actual raised weave before the optical test.
    # The cloth is static during these prescribed poses.
    from embreex.mesh_construction import TriangleMesh
    from embreex.rtcore_scene import EmbreeScene

    napkin = e.fabrics.items["napkin"]
    scene = EmbreeScene()
    surface = TriangleMesh(scene, napkin.draw()[napkin.faces, :3].astype("f"))
    tips = [np.unique(t.reshape(-1, 3), axis=0) for t in fingers(e.m, e.robot)]
    clearance = 0.0
    for _ in range(4):
        pose(e, False, clearance)
        gap = 0.1
        for local, body in zip(tips, ids[:2], strict=True):
            xyz = local @ e.d.xmat[body].reshape(3, 3).T + e.d.xpos[body]
            start = xyz.astype("f")
            start[:, 2] = 0.9
            distances = scene.run(
                start, np.tile(np.array([0, 0, -1], "f"), (len(start), 1)), output=1
            )["tfar"]
            height = np.maximum(0.74, 0.9 - distances)
            gap = min(gap, (xyz[:, 2] - height).min())
        if 0.00045 < gap < 0.0015:
            break
        clearance += 0.001 - gap
    del surface
    print(e.robot, "gap mm", gap * 1000, flush=True)
    assert 0.00045 < gap < 0.0015
    return clearance


def check(robot):
    with VisionApartment(robot=robot, sensors=("wrist",)) as v:
        r = v.gpu
        e = v.unwrapped
        e.reset(
            seed=3, options={"cloth": True, "clouds": 1, "mess": "slight", "layout": 7}
        )
        out = v.ctx.simple_framebuffer(r.size)
        cam = Camera()
        target = pose(e, False)
        cam.target = np.r_[target[:2], 0.757]
        cam.eye = cam.target + [0.156 if robot == "taku" else -0.156, -0.212, 0.113]
        cam.mm = 53
        relief = approach(e, r.hand_light.ids)
        near = 0
        for high in [False, True]:
            loc = pose(e, high, relief)
            print(robot, "raised" if high else "low", loc, flush=True)
            frames = []
            wrists = []
            for enabled in (False, True):
                r.surface["jawCount"] = len(r.hand_light.ids) if enabled else 0
                r.draw(cam, out)
                frames.append(np.frombuffer(out.read(), np.uint8).astype(int))
                label = "on" if enabled else "off"
                if not high:
                    snapshot(out, OUT / f"{robot}-{label}.png")
                    obs = v.observation(None)
                    assert v.observation_space.contains(obs)
                    wrists.append(obs["wrist"].astype(int))
                    Image.fromarray(obs["wrist"]).save(
                        OUT / f"{robot}-wrist-{label}.png"
                    )
                elif enabled:
                    snapshot(out, OUT / f"{robot}-raised.png")
                assert v.ctx.error == "GL_NO_ERROR"
            delta = (frames[0] - frames[1]).reshape(-1, 3).mean(axis=1)
            count = np.count_nonzero(delta > 3.0)
            print("darkened pixels", count, "peak", delta.max(), flush=True)
            if high:
                assert count < near / 5
            else:
                near = count
                changed = np.count_nonzero(abs(wrists[0] - wrists[1]).max(axis=2) > 2)
                print("wrist changed pixels", changed, flush=True)
                assert near > 100 and changed > 5
        # Clear the test surface. Keep the camera fixed and the stock
        # inverse kinematics, varying only the commanded height.
        e.reset(seed=3, options={"clouds": 1})
        e.d.joint("object_pose").qpos[:3] = [0.9, 0.3, 0.765]
        dark = []
        datum = 0.0
        for mm in (0, 12, 30):
            z = pose(e, False, mm * 0.001)[2]
            if mm == 0:
                datum = z
            np.testing.assert_allclose(z - datum, 0.001 * mm, atol=0.0002)
            frames = []
            for enabled in (False, True):
                r.surface["jawCount"] = len(r.hand_light.ids) if enabled else 0
                r.draw(cam, out)
                frames.append(np.frombuffer(out.read(), np.uint8).astype(int))
                if enabled:
                    snapshot(out, OUT / f"{robot}-wood-{mm}.png")
            delta = (frames[0] - frames[1]).reshape(-1, 3).mean(axis=1)
            dark.append(np.sort(delta)[-200:].mean())
            assert v.ctx.error == "GL_NO_ERROR"
        print(robot, "wood shading", dark, flush=True)
        assert dark[0] > dark[1] > dark[2]


if __name__ == "__main__":
    import sys

    OUT.mkdir(exist_ok=True, parents=True)
    for robot in sys.argv[1:] or ("piper", "so101", "taku"):
        check(robot)
