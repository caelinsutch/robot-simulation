"""Bake directional diffuse window bounce on the static apartment, using Embree."""

import json
from pathlib import Path

import numpy as np
from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene
from PIL import Image

from curtains import BAKES
from curtains import geometry as curtains
from skylight import RADIANCE

ROOT = Path(__file__).parent / "assets"
LIVE = ROOT / "live"
DIMS = (35, 30, 15)
SUN = np.array([-1, -0.14, 0.335], dtype="f")
SUN /= np.linalg.norm(SUN)
BEAM = np.array([2.95, 2.02, 1.12], "f")
SAMPLES = 512
BOUNCES = 3


def mean_color(path):
    c = np.asarray(Image.open(path).convert("RGB").resize((96, 96)), dtype="f") / 255
    return (c**2.2).mean(axis=(0, 1))


def geometry(closure=0.0):
    owners = json.loads((LIVE / "owners.json").read_text())
    tris = []
    colors = []
    fabric_ids = []
    for i, (name, color, image) in enumerate(
        json.loads((LIVE / "index.json").read_text())
    ):
        # Avoid freezing shadows from movable props into the indirect light.
        if owners[i] and not owners[i].startswith(("seat", "back")):
            continue
        with (LIVE / f"{i}.msh").open("rb") as f:
            nv, nn, nt, nf = map(int, np.fromfile(f, "i", 4))
            verts = np.fromfile(f, "f", 3 * nv).reshape(-1, 3)
            f.seek(4 * (3 * nn + 2 * nt), 1)
            idx = np.fromfile(f, "i", nf * 3).reshape(-1, 3)
        if name == "oat":
            v, idx = curtains(closure)
            fabric_ids = sum(map(len, tris)) + np.flatnonzero(v[idx[:, 0], 6] >= 0)
            verts = v[:, :3]
            nf = len(idx)
        if name == "rug":
            from rug import woven

            v, idx = woven()
            tris.append(v[idx, :3].astype("f"))
            # Keep the red field, ochre border and pale fringe distinct
            # in indirect sunlight. Average over each triangle's footprint.
            photo = Image.open(LIVE.parent / "scans/carpet-6761.jpg").convert("RGB")
            dye = (
                np.asarray(photo.resize((128, 264), Image.Resampling.BOX), dtype="f")
                / 255
            ) ** 2.2
            uv = v[idx, 6:8].mean(axis=1)
            x, y = np.clip(uv * [128, 264], 0, [127, 263]).astype(int).T
            sample = dye[y, x]
            luma = sample @ [0.2126, 0.7152, 0.0722]
            rgb = np.maximum(0.004, 1.13 * sample - 0.13 * luma[:, None]) * [
                0.84,
                0.73,
                0.67,
            ]
            rgb[uv[:, 0] < 0] = [0.49, 0.39, 0.27]
            colors.append(rgb)
            continue
        if name == "wool":
            idx = idx[(verts[idx, 2] > 0.04).all(axis=1)]
            nf = len(idx)
        tris.append(verts[idx])
        c = mean_color(LIVE / image) if image else np.array(color) ** 2.2
        colors.append(np.broadcast_to(c, (nf, 3)))
    floor = np.array([[-3.5, -3, 0], [3.5, -3, 0], [3.5, 3, 0], [-3.5, 3, 0]], "f")
    tris.append(floor[[[0, 1, 2], [0, 2, 3]]])
    colors.append(np.tile(mean_color(ROOT / "herringbone_parquet.jpg"), (2, 1)))
    triangles = np.concatenate(tris)
    fabric = np.zeros(len(triangles), bool)
    fabric[fabric_ids] = True
    return triangles, np.concatenate(colors).astype("f"), fabric


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)


def dot(x, y):
    return np.sum(x * y, axis=1)


def incident(scene, p, normals, rng):
    # Next-event estimation. Visibility rays cross the actual window frame.
    to_sun = np.broadcast_to(SUN, p.shape).copy()
    reach = (p[:, 0] + 3.57) / (-SUN[0])
    clear = scene.run(p, to_sun, output=1)["tfar"] > reach
    projected = p + to_sun * reach[:, None]
    clear &= (abs(projected[:, 1] + 0.8) < 1.3) & (abs(projected[:, 2] - 1.69) < 1.15)
    direct = (np.maximum(0, normals @ SUN) * clear)[:, None] * BEAM
    window = np.array([-3.30, -0.8, 1.69], "f") + (
        rng.random(p.shape, dtype="f") - 0.5
    ) * np.array([0, 2, 1.6], "f")
    delta = window - p
    d2 = dot(delta, delta)
    l = unit(delta)
    visible = scene.run(p, l, output=1)["tfar"] > np.sqrt(d2)
    solid = 3.2 * np.maximum(0, -l[:, 0]) / (np.pi * np.maximum(d2, 0.04))
    sky = (np.maximum(0, dot(normals, l)) * visible * solid)[:, None] * RADIANCE[
        (window[:, 2] >= 1.69).astype(int)
    ]
    return direct, sky


def sample(scene, albedo, fabric, points, rng):
    # Start with uniform incident directions at the grid points. At each hit,
    # sample direct daylight and continue with a cosine-weighted hemisphere ray.
    origin = np.repeat(points, SAMPLES, axis=0)
    rays = unit(rng.standard_normal(origin.shape, dtype="f"))
    radiance = np.zeros((len(origin), 6), dtype="f")
    throughput = np.ones_like(origin)
    direction = rays
    live = np.arange(len(rays))
    for bounce in range(BOUNCES):
        hit = scene.run(origin, direction, output=1)
        ok = hit["primID"] >= 0
        live = live[ok]
        if not len(live):
            break
        normals = unit(hit["Ng"][ok])
        normals[dot(normals, direction[ok]) > 0] *= -1
        origin = origin[ok] + direction[ok] * hit["tfar"][ok, None] + 0.001 * normals
        throughput = throughput[ok] * albedo[hit["primID"][ok]]
        beam, light = incident(scene, origin, normals, rng)
        # Backlit linen emits diffuse light towards the room. Approximate
        # the visible aperture at each hit, excluding wall and header.
        _, y, z = origin.T
        linen = (
            fabric[hit["primID"][ok]]
            & (z > 0.89)
            & (z < 2.49)
            & (abs(y + 0.8) < 1.0)
            & (normals[:, 0] > 0)
        )
        light[linen] += np.array([0.68, 0.69, 0.71]) * (
            0.26 + 0.74 * normals[linen, :1]
        )
        radiance[live, :3] += throughput * (beam + light)
        radiance[live, 3:] += throughput * light
        if bounce + 1 < BOUNCES:
            direction = unit(
                normals + unit(rng.standard_normal(origin.shape, dtype="f"))
            )
    weights = np.maximum(0, np.concatenate([rays, -rays], axis=1))
    return (
        weights.reshape(-1, SAMPLES, 6).transpose(0, 2, 1)
        @ radiance.reshape(-1, SAMPLES, 6)
    ) * (4 / SAMPLES)


def main(closure=0.0):
    rng = np.random.default_rng(235)
    scene = EmbreeScene()
    tris, albedo, fabric = geometry(closure)
    mesh = TriangleMesh(scene, tris)
    z, y, x = np.indices(DIMS[::-1], dtype="f")
    points = np.stack([x - 17, y - 14.5, z + 0.5], axis=-1).reshape(-1, 3) * 0.2
    field = np.concatenate(
        [sample(scene, albedo, fabric, p, rng) for p in np.array_split(points, 90)]
    )
    field = field.reshape(*DIMS[::-1], 6, 6)
    # Tent filter across neighbouring cells to suppress Monte Carlo noise.
    for axis in range(3):
        padded = np.pad(field, [(int(i == axis),) * 2 for i in range(5)], mode="edge")
        field = (
            2 * field
            + np.take(padded, range(field.shape[axis]), axis)
            + np.take(padded, range(2, field.shape[axis] + 2), axis)
        ) * 0.25
    print("Bounce irradiance", np.percentile(field, [25, 50, 90, 99, 100]))
    name = dict(BAKES)[closure]
    result = np.ascontiguousarray(field.transpose(3, 0, 1, 2, 4), dtype="f2")
    np.save(LIVE / name, result[..., :3])
    np.save(LIVE / ("diffuse-" + name), result[..., 3:])
    del mesh


if __name__ == "__main__":
    for amount, _ in BAKES:
        main(amount)
