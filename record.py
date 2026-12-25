"""Export compiled visual meshes and actual world transforms for offline rendering."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np

from bench import trial
from run import Apartment


def export(e):
    m = e.m
    items = []
    meshes = {}
    for i in range(m.ngeom):
        if m.geom_group[i] == 3:
            continue
        g = m.geom(i)
        mat = int(m.geom_matid[i])
        tex = m.material(mat).name if mat >= 0 else ""
        rgb = m.mat_rgba[mat, :3] if mat >= 0 else m.geom_rgba[i, :3]
        kind = mj.mjtGeom(m.geom_type[i]).name[7:].lower()
        mid = int(m.geom_dataid[i])
        if kind == "mesh":
            a, b = m.mesh_vertadr[mid], m.mesh_faceadr[mid]
            meshes[f"v{mid}"] = m.mesh_vert[a : a + m.mesh_vertnum[mid]]
            meshes[f"f{mid}"] = m.mesh_face[b : b + m.mesh_facenum[mid]]
        items.append(
            [
                i,
                g.name,
                kind,
                tex,
                rgb.tolist(),
                m.geom_size[i].tolist(),
                mid,
                int(m.geom_bodyid[i]),
            ]
        )
    Path("outputs/scene.json").write_text(json.dumps(items))
    np.savez("outputs/meshes.npz", **meshes)


if __name__ == "__main__":
    e = Apartment(detailed=False)
    export(e)
    frames = []

    def capture(e, stage, u):
        d = e.d
        frames.append((d.geom_xpos.copy(), d.geom_xmat.copy(), stage, u, d.qpos.copy()))

    result = trial(e, 3, record=capture)
    print(result)
    assert result["success"]
    p, A, stage, u, q = map(np.asarray, zip(*frames))
    np.savez(
        "outputs/motion.npz",
        p=p,
        A=A,
        stage=stage,
        u=u,
        q=q,
        camera=e.d.cam_xpos,
        axes=e.d.cam_xmat,
        fovy=e.m.cam_fovy,
    )
