"""Counter wall, pressed tiles and task lighting in world metres."""

import itertools
import json
from pathlib import Path

import numpy as np

from appliances import bevel
from bindings import save

LEFT, RIGHT = -1.85, 3.15
FOOT, HEAD = 0.94, 1.612
FACE, BACK = 2.912, 2.930
# Extent, depth and underside of each opal strip. The right shelf is higher.
STRIPS = ((-1.713, 0.432, 2.636, 1.610), (0.515, 2.897, 2.634, 1.705))
LAMPS = np.array(
    [
        (lo + (i + 0.5) * (hi - lo) / 8, y, z, (hi - lo) / 8)
        for lo, hi, y, z in STRIPS
        for i in range(8)
    ],
    "f",
)


def install(collider, w):
    import wall_controls

    wall_controls.install(collider, w)
    collider(
        w,
        "box",
        ((LEFT + RIGHT) / 2, (FACE + BACK) / 2, (FOOT + HEAD) / 2),
        ((RIGHT - LEFT) / 2, (BACK - FACE) / 2, (HEAD - FOOT) / 2),
        name="backsplash",
        friction=".39 .002 .0001",
    )
    for i, (lo, hi, y, z) in enumerate(STRIPS):
        collider(
            w,
            "box",
            ((lo + hi) / 2, y, z + 0.0075),
            ((hi - lo) / 2, 0.014, 0.0075),
            name=f"strip{i}",
        )


def tiles():
    rng = np.random.default_rng(518)
    # Balance the two end cuts instead of leaving a sliver in the offset course.
    for row in range(5):
        z = 0.945 + (row + 0.5) * 0.132
        edges = np.r_[
            LEFT + 0.005,
            np.arange(LEFT + 0.10 + 0.120 * (row % 2), RIGHT - 0.08, 0.24),
            RIGHT - 0.005,
        ]
        for lo, hi in itertools.pairwise(edges):
            x = (lo + hi) / 2
            a = (hi - lo) / 2 - 0.0016
            b = 0.0645
            y = FACE + rng.uniform(-0.00045, 0.00045)
            p = bevel([x, y + 0.005, z], [a, 0.005, b], 0.0023)
            p[:, 1] += rng.uniform(-0.002, 0.002) * (p[:, 0] - x) + rng.uniform(
                -0.003, 0.003
            ) * (p[:, 2] - z)
            yield p, x, a


def geometry():
    yield from tiles()

    # Negative half widths tag the recess, end profiles, silicone, channel and lens.
    def part(center, half, r, kind):
        return bevel(center, half, r), 0.0, -kind

    yield part((0.65, 2.9235, 1.276), (2.498, 0.0065, 0.334), 0.001, 1)
    for x in [LEFT + 0.0025, RIGHT - 0.0025]:
        yield part((x, 2.920, 1.276), (0.0025, 0.0095, 0.336), 0.0015, 2)
    yield part((0.65, 2.92, 1.609), (2.496, 0.0095, 0.003), 0.0015, 2)
    yield part((0.65, 2.915, 0.943), (2.497, 0.006, 0.003), 0.0028, 3)
    for lo, hi, y, z in STRIPS:
        mid = (lo + hi) / 2
        a = (hi - lo) / 2
        yield part((mid, y, z + 0.0095), (a, 0.014, 0.0055), 0.002, 4)
        yield part((mid, y, z + 0.002), (a - 0.003, 0.011, 0.002), 0.0018, 5)


def export(root):
    manifest = json.loads((root / "index.json").read_text())
    (i,) = [i for i, entry in enumerate(manifest) if entry[0] == "glaze"]
    data = np.concatenate(
        [np.c_[p, np.tile((x, a), (len(p), 1))] for p, x, a in geometry()]
    )
    save(root / f"{i}.msh", data)


if __name__ == "__main__":
    export(Path(__file__).parent / "assets/live")
