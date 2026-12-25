"""Closed hardcover books in metres. Local x points from spine to fore edge."""

import json
from pathlib import Path

import numpy as np

from appliances import bevel

ANGLES = (0.08, -0.12)
# Depth, height, thickness, weight, distance of the spine from the counter front.
ROW = [
    (0.212, 0.308, 0.044, 1.12, 0.357),
    (0.175, 0.237, 0.033, 0.59, 0.394),
    (0.194, 0.256, 0.038, 0.79, 0.379),
    (0.213, 0.285, 0.048, 1.17, 0.339),
    (0.159, 0.217, 0.030, 0.44, 0.416),
    (0.195, 0.286, 0.041, 0.92, 0.37),
    (0.187, 0.271, 0.036, 0.78, 0.364),
    (0.203, 0.264, 0.039, 0.87, 0.35),
]


def cookbooks():
    left = -1.725
    for i, (depth, height, width, mass, inset) in enumerate(ROW):
        centre = (left + width / 2, 2.22 + inset + depth / 2, 0.94 + height / 2)
        yield f"cookbook{i}", centre, (width / 2, depth / 2, height / 2), mass
        left += width + 0.004


def pieces(half, seed):
    a, b, c = half
    # Wrap both boards to just inside the tangent of the rounded spine.
    thick = 0.0027
    cover = []
    for side in [-1, 1]:
        board = bevel(
            [0.0028, 0, side * (c - thick / 2)], [a - 0.0028, b, thick / 2], 0.00105
        )
        u = (board[:, 0] + a - 0.0056) / (2 * a - 0.0056)
        cover.append(
            np.c_[
                board, 0.5 + side * (0.044 + 0.451 * u), 0.5 - 0.494 * board[:, 1] / b
            ]
        )
    # Sweep an oval case over the back of the signatures.
    t = np.linspace(-np.pi / 2, np.pi / 2, 25)
    spine = np.stack(
        [0.006 - a - 0.006 * np.cos(t), np.zeros_like(t), c * np.sin(t)], axis=1
    )
    contour = np.vstack([spine, [0.008 - a, 0, c - thick], [0.008 - a, 0, thick - c]])
    ring = np.c_[contour, 0.5 + 0.038 * contour[:, 2] / c, np.zeros(len(contour))]
    lower, upper = ring.copy(), ring.copy()
    lower[:, 1], upper[:, 1] = -b + 0.00025, b - 0.00025
    lower[:, 4], upper[:, 4] = 0.994, 0.006
    for u, v in [(lower, upper), (upper, lower)]:
        if u is lower:
            cover.append(
                np.stack(
                    [
                        u,
                        np.roll(v, -1, axis=0),
                        v,
                        u,
                        np.roll(u, -1, axis=0),
                        np.roll(v, -1, axis=0),
                    ],
                    axis=1,
                ).reshape(-1, 5)
            )
        # Close the ends with cloth over the two small headbands.
        center = np.repeat(u.mean(0, keepdims=True), len(u), axis=0)
        cap = np.stack([center, u, np.roll(u, -1, axis=0)], axis=1)
        cover.append((cap if u is upper else cap[:, ::-1]).reshape(-1, 5))
    # The stitched sections end a few millimetres inside the cover.
    rng = np.random.default_rng(seed)
    n = round((2 * c - 2 * thick) / 0.00225)
    dz = (c - thick) / n
    pages = []
    for j in range(n):
        edge = rng.uniform(-0.00023, 0.00023) - 0.0011 * (
            1 - ((j + 0.5) / n * 2 - 1) ** 2
        )
        head = rng.uniform(-0.00015, 0.00015)
        p = bevel(
            [0.0027 + edge / 2, head, (2 * j + 1 - n) * dz],
            [a - 0.0054 + edge / 2, b - 0.0031, dz],
            0.00013,
        )
        pages.append(np.c_[p, p[:, 0] + p[:, 1], p[:, 2]])
    return np.concatenate(cover), np.concatenate(pages)


def save(path, data):
    v, index = np.unique(data.astype("f"), axis=0, return_inverse=True)
    with path.open("wb") as f:
        np.array([len(v), 0, len(v), index.size // 3], "i").tofile(f)
        v[:, :3].copy().tofile(f)
        v[:, 3:].copy().tofile(f)
        index.astype("i").tofile(f)


def export(root):
    manifest = json.loads((root / "index.json").read_text())
    owners = json.loads((root / "owners.json").read_text())
    ids = {
        (row[0], owner): i
        for i, (row, owner) in enumerate(zip(manifest, owners, strict=True))
    }
    shelf = list(cookbooks())
    for k in range(10):
        if k < 2:
            name = f"book{k}"
            mat = f"binding{k}"
            centre = (1.065, -0.538, 0.756 + 0.031 * k)
            half = (0.107, 0.142, 0.015)
            ca, sa = np.cos(ANGLES[k]), np.sin(ANGLES[k])
            rotation = np.array([[ca, sa, 0], [-sa, ca, 0], [0, 0, 1]])
        else:
            name, centre, (c, a, b), _ = shelf[k - 2]
            mat = f"spine{k - 2}"
            half = (a, b, c)
            rotation = np.eye(3)[[1, 2, 0]]
        case = ids.get((mat, name), ids.get((mat, "")))
        page = ids.get(("leaves", name), ids.get(("porcelain", name)))
        if page is None:
            if k == 2:
                page = ids["porcelain", ""]
            else:
                page = len(owners)
                owners.append(None)
                manifest.append(None)
        for i, data in zip((case, page), pieces(half, k), strict=True):
            data[:, :3] = data[:, :3] @ rotation + centre
            owners[i] = name
            save(root / f"{i}.msh", data)
        manifest[case] = [mat, [1.0, 1.0, 1.0], f"case{k}.png"]
        manifest[page] = ["leaves", [0.91, 0.847, 0.733], None]
    (root / "owners.json").write_text(json.dumps(owners))
    (root / "index.json").write_text(json.dumps(manifest))


if __name__ == "__main__":
    export(Path(__file__).parent / "assets/live")
