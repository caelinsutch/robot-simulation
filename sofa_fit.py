"""Compare the sewn sofa covers with the physical contact envelopes in metres."""

import numpy as np

from folds import crossings
from run import Apartment


def support_errors(m, d, p):
    # Fibonacci directions test tilted approaches as well as the principal axes.
    j = np.arange(512) + 0.5
    z = 1 - 2 * j / len(j)
    r = np.sqrt(1 - z * z)
    a = j * np.pi * (3 - np.sqrt(5))
    directions = np.stack((r * np.cos(a), r * np.sin(a), z))
    center = d.xpos[p.body]
    cover = (p.p - center) @ directions
    surface = cover.max(0)
    # The original boxes were centered at the cell frames with half-sizes
    # equal to the corresponding rest offsets. Compare on the same shape.
    baseline = (abs(m.body_pos[p.cells[0]]) @ abs(directions)) * 2
    points = np.vstack(
        [
            hull @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - center
            for g, hull in zip(p.fill_ids, p.hulls, strict=True)
        ]
    )
    support = (points @ directions).max(0)
    return abs(surface - baseline), abs(surface - support)


def check(env):
    env.reset(seed=3)
    m, d = env.m, env.d
    pieces = [env.fabrics.items[f"pillow{i}"] for i in range(3)]
    for p in pieces:
        assert len(p.hulls) == 8 and np.isclose(p.mass, 0.68)
        assert not np.isin(d.contact.geom, p.fill_ids).any()
        old, new = support_errors(m, d, p)
        print(
            p.name,
            "mean / max support error (mm), boxes",
            (np.array([old.mean(), old.max()]) * 1000).round(3),
            "hulls",
            (np.array([new.mean(), new.max()]) * 1000).round(3),
            flush=True,
        )
        assert new.mean() < old.mean() and new.max() < 0.003
        # Check that the plane lists seen by the textile solver actually
        # enclose all the vertices in the corresponding MuJoCo mesh.
        for g, vertices in zip(p.fill_ids, p.hulls, strict=True):
            f = env.fabrics
            row = np.searchsorted(f.idx, g)
            start, count = f.boxes[row, 15:].astype(int)
            planes = f.planes[start : start + count]
            error = (vertices - f.offset[row]) @ planes[:, :3].T - planes[:, 3]
            assert error.max() < 1e-5 and np.max(abs(error.max(0))) < 1e-5
    idle = env.normalize(d.ctrl.copy())
    for tick in range(100):
        env.step(idle)
        if tick % 10 == 9:
            for p in pieces:
                assert not crossings(p), (tick, p.name)
    for p in pieces:
        speed = np.linalg.norm(d.joint("free_" + p.name).qvel[:3])
        gap = p.p[:, 2].min() - p.filling_bottom(d)
        print(
            p.name,
            "resting vertical gap (mm)",
            round(1000 * gap, 2),
            "speed (mm/s)",
            round(1000 * speed, 2),
            flush=True,
        )
        assert abs(gap) < 0.005 and speed < 0.002
    assert not d.warning.number.any()


if __name__ == "__main__":
    with Apartment() as env:
        check(env)
