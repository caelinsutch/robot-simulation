"""Measure yarn spacing on the actual rounded panels before rendering."""

import numpy as np

from textiles import pillow


def check(k, index, flat=False):
    p, ids, tex, _, _ = pillow(f"pillow{k}", flat, index)
    grid = p[ids].reshape(2, 25, 25, 3)
    faces = tex.reshape(2, 25, 25, 2)
    np.testing.assert_array_equal(faces[0], faces[1])
    unit = (faces[0] - tex.min(0)) / np.ptp(tex, axis=0)
    for axis in (0, 1):
        lines = np.moveaxis(unit[..., 1 - axis], axis, 1)
        np.testing.assert_allclose(lines[:, 0], 0, atol=1e-7)
        np.testing.assert_allclose(lines[:, -1], 1)
        assert np.diff(lines, axis=1).min() > 0
    # Check both diagonal choices at corners of the triangulation.
    for sign in (-1, 1):
        q = unit[::sign]
        for step in (-1, 1):
            t = q[:, ::step]
            a = np.diff(t, axis=1)[:-1]
            b = np.diff(t, axis=0)[:, :-1]
            assert (sign * step * np.linalg.det(np.stack((a, b), -1)) > 0).all()
            cosine = (a * b).sum(-1) / (
                np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
            )
            assert np.abs(cosine).max() < 0.65
    for axis in (1, 2):
        # Spacing perpendicular to the crossing yarns along a solver edge.
        length = np.linalg.norm(np.diff(grid, axis=axis), axis=-1)
        density = length / np.linalg.norm(np.diff(faces, axis=axis), axis=-1)
        low, mean, high = np.percentile(density, [5, 50, 95])
        print(k, flat, axis, "95th / 5th spacing", round(high / low, 3))
        assert high / low < (1.35 if k == 3 else 2.0)
        assert 0.95 < mean < 1.4 if k != 3 else 0.4 < mean < 0.5


if __name__ == "__main__":
    import json

    from textiles import LIVE

    owners = json.loads((LIVE / "owners.json").read_text())
    for k in range(3):
        check(k, owners.index(f"pillow{k}"))
    check(3, None)
    check(3, None, True)
