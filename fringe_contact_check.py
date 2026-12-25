"""Probe strand centerlines independently of the native contact pass."""

import numpy as np

from fringe_check import inspect
from lounging import drapes
from run import Apartment


def overlaps(t):
    tails = t.fringe.p[:, 1:]
    strands = tails.reshape(-1, 3)
    a, b, c = t.p[t.tri].transpose(1, 0, 2)
    u, v = b - a, c - a
    n = np.cross(u, v)
    norm = np.linalg.norm(n, axis=1)
    # Check projections into nonlocal triangles, excluding the adjacent
    # stitch (one strand for every half edge).
    near = (a < strands.max(0) + 0.07).all(axis=1)
    near &= (a > strands.min(0) - 0.07).all(axis=1)
    i, j = np.nonzero(np.sum((a[near, None] - strands) ** 2, axis=2) < 0.06**2)
    i = np.flatnonzero(near)[i]
    keep = (norm[i] > 1e-9) & (
        (t.tri[i].max(1) % t.n < t.n - 2)
        | (abs(t.tri[i, 0] // t.n - j // (2 * tails.shape[1])) > 1)
    )
    i, j = i[keep], j[keep]
    d = strands[j] - a[i]

    def dot(x, y):
        return np.sum(x * y, axis=1)

    s = dot(np.cross(d, v[i]), n[i]) / norm[i] ** 2
    r = dot(np.cross(u[i], d), n[i]) / norm[i] ** 2
    gap = abs(dot(n[i], d) / norm[i])
    mask = (s >= 0) & (r >= 0) & (s + r <= 1) & (gap < 0.003)
    # Count pairs of samples from different bundles closer than a yarn diameter.
    ii, jj = np.triu_indices(len(tails), 1)
    crowded = np.sum(((tails[ii, :, None] - tails[jj, None, :]) ** 2).sum(3) < 0.003**2)
    return np.array([len(np.unique(j[mask])), crowded])


def test(e):
    stats = []
    for level, bank in zip(("slight", "busy"), drapes(), strict=True):
        for k in range(len(bank)):
            e.reset(seed=3, options={"mess": level, "layout": k})
            t = e.fabrics.items["throw"]
            inspect(t)
            initial = t.fringe.p.copy()
            settled = overlaps(t)
            t.fringe.reset(t.p)
            raw = overlaps(t)
            e.fabrics.settle_fringe(e.d)
            np.testing.assert_array_equal(initial, t.fringe.p)
            stats.append([raw, settled])
    raw, final = np.sum(stats, axis=0)
    print(
        "cloth proximity and crowded pairs before and after settling",
        raw,
        final,
        flush=True,
    )
    assert final[0] == 0 and final[1] < raw[1] * 0.01


def sweep(e):
    # Prescribe a U-fold in the same 47x47 grid. The lower surface
    # approaches the free ends from below. Repeat with a moving rigid box.
    t = e.fabrics.items["throw"]
    f = t.fringe

    def place(z, width=0.605):
        g = t.p.reshape(t.n, t.n, 3)
        g[:, :, 1] = np.linspace(-0.605, 0.605, t.n)[:, None]
        g[:, :, 0] = np.arange(t.n - 1, -1, -1) * -0.024
        g[:, :, 2] = 0.3
        g[:, :-6, 0] = np.arange(t.n - 7, -1, -1) * 0.024 - 0.12
        g[:, :-6, 2] = z
        g[:, :-6, 1] = np.linspace(-width, width, t.n)[:, None]

    for mode in ("free", "cloth", "edge", "box"):
        place(0.18)
        f.reset(t.p)
        box = np.array([[0, 0, 0, 1, 1, 0.1, *np.eye(3).ravel(), 0, 0]], "f")
        gaps = []
        for j in range(70):
            level = min(0.272, 0.225 + j * 0.001)
            if mode in ("cloth", "edge"):
                place(level, 0.675 if mode == "cloth" else 0.605)
            box[0, 2] = level - 0.1
            f.advance(t.p, box if mode == "box" else None, box[:, 3:6], None)
            inspect(t)
            xyz = f.data[..., :3].reshape(-1, 3)
            if mode == "edge":
                # A tip that overhangs the finite sheet is free to swing
                # below it. Test all vertices directly above the sheet.
                xyz = xyz[abs(xyz[:, 1]) <= 0.605]
            gaps.append(float(xyz[:, 2].min() - level))
        print(mode, "minimum gap mm", 1000 * min(gaps), flush=True)
        if mode == "free":
            assert gaps[-1] < -0.02
        else:
            assert min(gaps) > -1e-5
            assert gaps[-1] < 0.003
            assert not overlaps(t).any()


if __name__ == "__main__":
    with Apartment() as e:
        test(e)
        sweep(e)
