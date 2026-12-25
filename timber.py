"""Walnut dining table. Dimensions in metres, board axes aligned to the grain."""

import json
from itertools import pairwise
from pathlib import Path

import numpy as np

from appliances import bevel


def aprons():
    for sign in (-1, 1):
        yield (0.91 + sign * 0.295, 0, 0.636), (0.011, 0.656, 0.044)
        yield (0.91, sign * 0.69, 0.636), (0.256, 0.011, 0.044)


def stock():
    edges = (0.54, 0.692, 0.824, 0.984, 1.119, 1.28)
    for lo, hi in pairwise(edges):
        yield ((lo + hi) / 2, 0, 0.71), ((hi - lo) / 2, 0.78, 0.03), 0.0045
    for x in (0.62, 1.2):
        for y in (-0.69, 0.69):
            yield (x, y, 0.34), (0.034, 0.034, 0.34), 0.003
    for p, h in aprons():
        yield p, h, 0.0018


def boards():
    for i, (center, half, r) in enumerate(stock()):
        p = bevel(center, half, r)
        # The boards are planed flush after gluing. Remove the hidden side
        # walls and extend the last tangent ring to each interior glue line.
        # Keep the outer roundover and the curve across the end grain.
        if i < 5:
            for side in (-1, 1):
                if (side < 0 and i == 0) or (side > 0 and i == 4):
                    continue
                d = half[0] - side * (p[:, 0] - center[0])
                keep = (d >= r - 1e-8).reshape(-1, 3).all(axis=1)
                p[abs(d - r) < 1e-8, 0] = center[0] + side * half[0]
                p = p.reshape(-1, 3, 3)[keep].reshape(-1, 3)
        along = int(np.argmax(half))
        cross, depth = [j for j in range(3) if j != along]
        # Project the scan along the length. Wrap the face over both arrises
        # so growth lines continue down the sides without a projection seam.
        x, z = p[:, cross] - center[cross], p[:, depth] - center[depth]
        t = np.clip((abs(x) - half[cross] + r) / r, 0, 1)
        if i < 5:
            t[(x < 0) & (i > 0) | (x > 0) & (i < 4)] = 0
        across = x + np.sign(x) * t * (half[depth] - z)
        uv = np.c_[p[:, along] * 0.56 + 0.317 * i, across * 0.73 + 0.193 * i]
        yield np.c_[p, uv]


def export(root):
    manifest = json.loads((root / "index.json").read_text())
    owners = json.loads((root / "owners.json").read_text())
    (i,) = [
        i for i, entry in enumerate(manifest) if entry[0] == "apt_oak" and not owners[i]
    ]
    path = root / f"{i}.msh"
    with path.open("rb") as f:
        n, nn, nt, nf = np.fromfile(f, "i", 4)
        assert nn == 0 and nt == n
        v = np.fromfile(f, "f", n * 3).reshape(-1, 3)
        uv = np.fromfile(f, "f", n * 2).reshape(-1, 2)
        faces = np.fromfile(f, "i", nf * 3).reshape(-1, 3)
    table = (abs(v[:, 0] - 0.91) < 0.38) & (abs(v[:, 1]) < 0.79) & (v[:, 2] < 0.75)
    assert table.any() and (table[faces].any(1) == table[faces].all(1)).all()
    other = np.c_[v, uv][faces[~table[faces].any(1)].ravel()]
    data = np.concatenate([other, *boards()]).astype("f")
    vertices, idx = np.unique(data, axis=0, return_inverse=True)
    with path.open("wb") as f:
        np.array([len(vertices), 0, len(vertices), idx.size // 3], "i").tofile(f)
        vertices[:, :3].copy().tofile(f)
        vertices[:, 3:].copy().tofile(f)
        idx.astype("i").tofile(f)


if __name__ == "__main__":
    export(Path(__file__).parent / "assets/live")
