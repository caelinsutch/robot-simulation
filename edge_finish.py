"""Mesh-local filtered normals for close inspection of the robot hands."""

import numpy as np

from robot_finish import LIVE, load_surfaces


def pitch_for(mesh):
    if mesh.startswith("dynaclaw_"):
        if "_nail_" in mesh:
            return 0.00015
        return 0.00031 if mesh.endswith("_1") else 0.00041
    if mesh in ("link7", "link8"):
        return 0.00034
    if mesh in (
        "moving_jaw_so101_v1",
        "wrist_roll_follower_so101_v1",
        "wrist_roll_follower_so101_camera_mount",
    ):
        return 0.00041
    if mesh.startswith("sts3215"):
        return 0.00031
    if mesh == "link6" or "wrist_roll_link_surface_" in mesh:
        return 0.00076
    return None


def filtered_normals(verts, faces, pitch):
    # Area-stratified samples keep the filter independent of triangle density.
    # Smoothed source normals preserve curves on lightly tessellated cylinders.
    xyz = verts[:, :3]
    lo = xyz.min(0) - 3 * pitch
    dims = np.ceil((xyz.max(0) - lo) / pitch).astype(int) + 4
    a, b, c = xyz[faces].transpose(1, 0, 2)
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    cdf = area.cumsum(dtype=float)
    count = int(np.ceil(cdf[-1] * 18 / pitch**2))
    rng = np.random.default_rng(47)
    field = np.zeros((*dims[::-1], 4), dtype="f")
    for start in range(0, count, 120000):
        size = min(120000, count - start)
        u, v, w = rng.random((3, size))
        u = np.sqrt(u)
        weights = np.stack([1 - u, u * (1 - v), u * v], axis=1).astype("f")
        tri = faces[
            np.searchsorted(cdf, (start + np.arange(size) + w) * cdf[-1] / count)
        ]
        data = np.einsum("ij,ijk->ik", weights, verts[tri, :6])
        ijk = np.rint((data[:, :3] - lo) / pitch).astype(int)
        normal = data[:, 3:6]
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
        np.add.at(
            field,
            tuple(ijk.T[::-1]),
            np.column_stack([normal, np.ones(size, dtype="f")]),
        )
    # Separable binomial blur. The padded border prevents wrap at the edges.
    for axis in range(3):
        for _ in range(2):
            field = (
                0.25 * (np.roll(field, 1, axis) + np.roll(field, -1, axis))
                + 0.5 * field
            )
    length = np.linalg.norm(field[..., :3], axis=3)
    field[..., :3] /= np.maximum(length[..., None], 1e-6)
    field[..., 3] = np.where(
        field[..., 3] > 0.15, 1 - length / np.maximum(0.15, field[..., 3]), 0
    )
    field[..., :3] = 0.5 + 0.5 * field[..., :3]
    atlas = np.rint(np.clip(field, 0, 1) * 255).astype("u1")
    nz, ny, nx = atlas.shape[:3]
    cols = int(np.ceil(np.sqrt(nz * ny / nx)))
    rows = (nz + cols - 1) // cols
    atlas = np.pad(atlas, ((0, rows * cols - nz), (0, 0), (0, 0), (0, 0)))
    atlas = (
        atlas.reshape(rows, cols, ny, nx, 4)
        .transpose(0, 2, 1, 3, 4)
        .reshape(rows * ny, cols * nx, 4)
    )
    return atlas, np.r_[lo, pitch, nx, ny, cols].astype("f")


def bake(robot):
    from arms import FILES
    from assemble import TAKU, load

    m = load(FILES.get(robot, TAKU), detailed=False)
    result = {}
    for i, (vertices, faces, _) in load_surfaces(m, robot):
        mesh = m.mesh(m.geom_dataid[i]).name
        pitch = pitch_for(mesh)
        if pitch is None or mesh in result:
            continue
        atlas, params = filtered_normals(vertices, faces, pitch)
        result[mesh] = atlas
        result[mesh + "_params"] = params
        print(robot, mesh, atlas.shape, flush=True)
    np.savez_compressed(LIVE / f"{robot}_edges.npz", **result)


def load_edges(ctx, model, robot, finishes):
    """Keep one texture for repeated hands or servos sharing a mesh."""
    loaded = {}
    result = {}
    with np.load(LIVE / f"{robot}_edges.npz") as data:
        for i in finishes:
            name = model.mesh(model.geom_dataid[i]).name
            if pitch_for(name) is None:
                continue
            if name not in loaded:
                atlas = data[name]
                params = data[name + "_params"]
                tex = ctx.texture(atlas.shape[1::-1], 4, atlas.tobytes())
                tex.repeat_x = tex.repeat_y = False
                loaded[name] = tex, tuple(params[:4]), tuple(params[4:])
            result[i] = loaded[name]
    return result


if __name__ == "__main__":
    import sys

    for robot in sys.argv[1:] or ("piper", "so101", "taku"):
        bake(robot)
