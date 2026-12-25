"""Count proper edge/triangle crossings, excluding shared vertices."""

import numpy as np


def crossings(piece):
    faces = piece.tri
    edges = np.unique(
        np.sort(
            np.vstack((faces[:, [0, 1]], faces[:, [0, 2]], faces[:, [1, 2]])), axis=1
        ),
        axis=0,
    )
    v = piece.p
    tri = v[faces]
    lo = tri.min(1)
    hi = tri.max(1)
    points = v[edges]
    left = points.min(1)
    right = points.max(1)
    # Bin edge centres into 5 cm cells. Query the full bounding box of
    # each bin, including long edges. The exact overlap filter follows.
    bins = np.floor((left + right) * 10).astype(np.int64)
    keys = bins @ np.array([1, 1024, 1048576])
    order = np.argsort(keys)
    first = np.r_[0, np.flatnonzero(np.diff(keys[order])) + 1]
    lower = np.minimum.reduceat(left[order], first, axis=0)
    upper = np.maximum.reduceat(right[order], first, axis=0)
    # Sweep triangle bounds along the widest axis.
    axis = np.ptp(v, axis=0).argmax()
    a, b = np.nonzero(
        (lower[:, axis, None] <= hi[:, axis]) & (upper[:, axis, None] >= lo[:, axis])
    )
    valid = ((lower[a] <= hi[b]) & (upper[a] >= lo[b])).all(1)
    a, b = a[valid], b[valid]
    counts = np.diff(np.r_[first, len(order)])[a]
    j = np.repeat(b, counts)
    i = order[
        np.repeat(first[a] - np.cumsum(counts) + counts, counts) + np.arange(len(j))
    ]
    keep = ((left[i] <= hi[j]) & (right[i] >= lo[j])).all(1)
    i, j = i[keep], j[keep]
    shared = (edges[i, :, None] == faces[j, None, :]).any((1, 2))
    start, end = points[i[~shared]].transpose(1, 0, 2)
    a, b, c = tri[j[~shared]].transpose(1, 0, 2)
    ray = end - start
    h = np.cross(ray, c - a)

    def dot(u, v):
        return np.einsum("ij,ij->i", u, v)

    det = dot(b - a, h)
    inv = 1.0 / np.where(abs(det) > 1.0e-12, det, np.inf)
    u = dot(start - a, h) * inv
    q = np.cross(start - a, b - a)
    w = dot(ray, q) * inv
    t = dot(c - a, q) * inv
    return int(np.sum((u > 0) & (w > 0) & (u + w < 1) & (t > 0) & (t < 1)))


if __name__ == "__main__":
    from run import Apartment

    with Apartment() as e:
        e.reset(seed=3)
        p = e.fabrics.items["throw"]
        for k in range(202):
            if k == 60:
                p.grab = np.linalg.norm(p.p - [-2.40, -0.55, 0.61], axis=1).argmin()
                start = p.p[p.grab].copy()
            if 60 <= k < 121:
                p.target[:] = start + np.array([0.03, 0.2, 0.33]) * (k - 60) / 60
            if k == 121:
                p.grab = -1
            hits = crossings(p)
            if hits or k % 20 == 0:
                print(k, hits, np.max(abs(p.p - p.prev)), flush=True)
            assert hits == 0, (k, hits)
            e.step(e.normalize(e.d.ctrl))
