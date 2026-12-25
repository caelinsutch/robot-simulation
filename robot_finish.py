"""Bake crease-preserving normals and short-range visibility on each rigid link."""

from pathlib import Path

import mujoco as mj
import numpy as np

LIVE = Path(__file__).parent / "assets/live"


def parts(m):
    for i in np.flatnonzero(
        (m.geom_bodyid != 0) & (m.geom_group == 2) & (m.geom_dataid >= 0)
    ):
        mesh = m.mesh(m.geom_dataid[i]).name
        if not mesh.startswith("interior_"):
            yield i, mesh


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-18)


def surfaces(points, faces):
    # Some STL vertex normals span opposite sides of a chamfer. Rebuild at
    # corners, welding positions only for the normal calculation, keeping UVs.
    _, weld = np.unique(np.round(points, 6), axis=0, return_inverse=True)
    tri = points[faces].astype("d")
    edge = unit(np.roll(tri, -1, axis=1) - tri)
    other = unit(np.roll(tri, 1, axis=1) - tri)
    angles = np.arccos(np.clip((edge * other).sum(2), -1, 1)).ravel()
    norm = unit(np.cross(edge[:, 0], other[:, 0]))
    face_n = np.repeat(norm, 3, axis=0)
    ids = weld[faces.ravel()]
    # Local adjacency in CSR form. Only average faces within 40 degrees.
    order = np.argsort(ids)
    degree = np.bincount(ids)
    offset = np.cumsum(degree) - degree
    out = np.zeros_like(face_n)
    for k in range(degree.max()):
        ii = np.flatnonzero(degree[ids] > k)
        jj = order[offset[ids[ii]] + k]
        neighbors = face_n[jj]
        keep = np.einsum("ij,ij->i", neighbors, face_n[ii]) > 0.766
        out[ii] += neighbors * (angles[jj] * keep)[:, None]
    normal = unit(out)
    bad = np.linalg.norm(normal, axis=1) < 0.5
    normal[bad] = [0, 0, 1]
    unique, inverse = np.unique(
        np.c_[faces.ravel(), np.rint(normal * 10000).astype(int)],
        axis=0,
        return_inverse=True,
    )
    vi = unique[:, 0]
    n = unit(unique[:, 1:].astype("f"))
    idx = inverse.reshape(-1, 3)
    assert np.array_equal(vi[idx], faces)
    return vi, n, idx


def visibility(scene, pos, normals, phase=0.0):
    # Cosine-weighted Fibonacci samples. Distances fade out within 38 mm.
    k = np.arange(64, dtype="f") + 0.5
    r = np.sqrt(k / len(k))
    phi = k * 2.39996323 + phase
    samples = np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(1 - r * r)], axis=1)
    result = []
    for start in range(0, len(pos), 4096):
        n = normals[start : start + 4096]
        tangent = unit(np.cross(n, np.eye(3, dtype="f")[np.argmin(abs(n), axis=1)]))
        rays = samples @ np.stack([tangent, np.cross(n, tangent), n], axis=1)
        origin = pos[start : start + 4096] + n * 0.00019
        dist = scene.run(
            np.repeat(origin, len(k), axis=0), rays.reshape(-1, 3), output=1
        )["tfar"]
        result.append(1 - np.maximum(0, 1 - dist.reshape(-1, len(k)) / 0.038).mean(1))
    return np.concatenate(result)


def bake(robot):
    from embreex.mesh_construction import TriangleMesh
    from embreex.rtcore_scene import EmbreeScene

    from arms import FILES
    from assemble import TAKU, load

    m = load(FILES.get(robot, TAKU), detailed=False)
    groups = {}
    for index, (i, name) in enumerate(parts(m)):
        j = m.geom_dataid[i]
        a = m.mesh_vertadr[j]
        b = m.mesh_faceadr[j]
        p = m.mesh_vert[a : a + m.mesh_vertnum[j]]
        faces = m.mesh_face[b : b + m.mesh_facenum[j]]
        R = np.empty(9)
        mj.mju_quat2Mat(R, m.geom_quat[i])
        R = R.reshape(3, 3).T.astype("f")
        local = p @ R + m.geom_pos[i].astype("f")
        groups.setdefault(m.geom_bodyid[i], []).append(
            (index, name, p, local, faces, R)
        )
    archive = {}
    for rows in groups.values():
        scene = EmbreeScene()
        geometry = TriangleMesh(
            scene, np.concatenate([local[f] for _, _, _, local, f, _ in rows])
        )
        for index, name, p, local, f, R in rows:
            vi, n, idx = surfaces(p, f)
            ao = visibility(scene, local[vi], n @ R)
            assert np.isfinite(ao).all() and ao.min() >= 0 and ao.max() <= 1
            key = f"{index}_{name}"
            archive[key + "_vertex"] = vi.astype("i")
            archive[key + "_normal"] = np.c_[n, ao].astype("f2")
            archive[key + "_index"] = idx.astype("i")
            print(key, len(vi), np.round(ao.mean(), 3), flush=True)
        del geometry
    np.savez_compressed(LIVE / f"{robot}_finish.npz", **archive)


def finish_id(robot, mesh, material):
    """Match the supplied visual parts to shader finish families."""
    if material in ("dynaclaw_aluminum", "connector_silver"):
        return 2
    if material in ("dynaclaw_green", "photo_green"):
        return 3
    if material == "dynaclaw_black":
        return 6
    if mesh == "head_roll_link_surface_3":
        return 8
    if "lidar_cover" in mesh:
        return 4
    if robot == "so101":
        return 6 if mesh.startswith("sts3215") else 5
    if material in ("photo_black", "black_mat", "dark_gray_mat", "darker_gray_mat"):
        return 6
    if robot == "piper" and material == "gray_mat":
        return 7
    return 1


def fit_piper_tip(m, i, xyz, norm):
    """Fit the visible distal edge to its physical stop without moving the mount."""
    b = m.body(m.geom_bodyid[i])
    ids = np.arange(b.geomadr[0], b.geomadr[0] + b.geomnum[0])
    boxes = ids[m.geom_type[ids] == mj.mjtGeom.mjGEOM_BOX]
    sign = 1 if b.name == "link7" else -1
    stop = (sign * m.geom_pos[boxes, 1] + m.geom_size[boxes, 1]).max()
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, m.geom_quat[i])
    axis = sign * rotation.reshape(3, 3)[1]
    y = xyz @ axis + sign * m.geom_pos[i, 1]
    # The upstream STL overhangs both pad boxes by 4.968 mm. Blend the
    # offset over the distal 35 mm and transform normals by the inverse transpose.
    length = 0.035
    overhang = y.max() - stop
    u = np.clip(1 + (y - y.max()) / length, 0, 1)
    scale = 1 - overhang * 6 * u * (1 - u) / length
    points = xyz - np.outer(overhang * u * u * (3 - 2 * u), axis)
    corrected = norm.copy()
    corrected[:, :3] = unit(
        norm[:, :3] + np.outer((norm[:, :3] @ axis) * (1 / scale - 1), axis)
    )
    return points.astype("f"), corrected


def load_surfaces(m, robot):
    # Keep triangle order identical to MuJoCo for all parts.
    with np.load(LIVE / f"{robot}_finish.npz") as data:
        for idx, (i, name) in enumerate(parts(m)):
            key = f"{idx}_{name}"
            source = data[key + "_vertex"]
            norm = data[key + "_normal"]
            faces = data[key + "_index"]
            j = m.geom_dataid[i]
            a = m.mesh_faceadr[j]
            if not np.array_equal(
                source[faces], m.mesh_face[a : a + m.mesh_facenum[j]]
            ):
                raise ValueError(
                    f"Stale visual mesh {name}. Run robot_finish.py {robot}"
                )
            xyz = m.mesh_vert[m.mesh_vertadr[j] + source]
            if robot == "piper" and name in ("link7", "link8"):
                xyz, norm = fit_piper_tip(m, i, xyz, norm)
            uv = np.zeros((len(source), 2), "f")
            if m.mesh_texcoordnum[j]:
                assert np.array_equal(
                    source[faces], m.mesh_facetexcoord[a : a + len(faces)]
                )
                uv = m.mesh_texcoord[m.mesh_texcoordadr[j] + source]
            mat = m.mat(m.geom_matid[i]).name
            yield i, (np.c_[xyz, norm, uv], faces, finish_id(robot, name, mat))


if __name__ == "__main__":
    import sys

    from arms import MODELS

    for robot in sys.argv[1:] or MODELS:
        bake(robot)
