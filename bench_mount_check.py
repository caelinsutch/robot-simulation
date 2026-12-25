"""Check the bolt pattern against the imported solids and capture the fitted arms."""

from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from arms import FILES
from bench_mount import TARGET, bores, hardware
from realtime import Camera, snapshot
from robot_finish import parts
from vision import VisionApartment

FOLDER = Path("outputs/mount")


def fit(robot):
    from embreex.mesh_construction import TriangleMesh
    from embreex.rtcore_scene import EmbreeScene

    m = mj.MjModel.from_xml_path(str(FILES[robot]))
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    i = next(i for i, name in parts(m) if name == TARGET[robot])
    j = m.geom_dataid[i]
    a, b = m.mesh_vertadr[j], m.mesh_faceadr[j]
    p = (
        m.mesh_vert[a : a + m.mesh_vertnum[j]] @ d.geom_xmat[i].reshape(3, 3).T
        + d.geom_xpos[i]
    )
    triangles = p[m.mesh_face[b : b + m.mesh_facenum[j]]]
    scene = EmbreeScene()
    geom = TriangleMesh(scene, triangles.astype("f"))
    centers = np.array(bores(robot)) * 0.001
    # Verify empty bore, then intersect the bearing surface at 4 mm.
    rays = np.repeat(centers, 2, axis=0)
    rays[1::2, 1] += 0.004
    origin = np.c_[rays, np.full(len(rays), 0.03)].astype("f")
    hits = scene.run(
        origin, np.tile(np.array([0, 0, -1], "f"), (len(origin), 1)), output=1
    )["tfar"]
    assert (hits[::2] > 1.0).all(), hits
    np.testing.assert_allclose(
        0.03 - hits[1::2], 0.0143 if robot == "so101" else 0.004, atol=0.00009
    )
    v = hardware(robot)
    np.testing.assert_allclose(np.linalg.norm(v[:, 3:6], axis=1), 1.0, atol=1e-6)
    for center, bolt in zip(centers, np.split(v, 4), strict=True):
        np.testing.assert_allclose(
            (bolt[:, :2].min(0) + bolt[:, :2].max(0)) / 2, center, atol=0.00001
        )
    del geom


def capture(robot):
    with VisionApartment(robot=robot, sensors=("bench", "wrist")) as vision:
        obs, _ = vision.reset(
            seed=3,
            options={"household": True, "mess": "busy", "layout": 18, "clouds": 1},
        )
        assert vision.observation_space.contains(obs)
        r = vision.gpu
        Image.fromarray(obs["bench"]).save(FOLDER / f"{robot}-bench.png")
        out = vision.ctx.simple_framebuffer(r.size)
        cam = Camera()
        cam.target = np.array([1.115, -0.235, 0.775])
        cam.eye = cam.target + np.array([-0.22, -0.24, 0.155]) * (
            1.35 if robot == "piper" else 1
        )
        cam.mm = 49
        r.draw(cam, out)
        snapshot(out, FOLDER / f"{robot}-detail.png")
        frame = np.frombuffer(out.read(), np.uint8).astype(int)
        r.surface["mountSpan"] = 0.0
        r.draw(cam, out)
        ref = np.frombuffer(out.read(), np.uint8).astype(int)
        gain = (ref - frame).reshape(-1, 3).mean(axis=1)
        count = np.count_nonzero(gain > 4)
        print(robot, "contact pixels", count, "peak", gain.max(), flush=True)
        assert count > 500 and vision.ctx.error == "GL_NO_ERROR"


if __name__ == "__main__":
    FOLDER.mkdir(exist_ok=True, parents=True)
    for name in FILES:
        fit(name)
    for name in FILES:
        capture(name)
