"""Seeded throw and pillow arrangements for the detailed apartment."""

import numpy as np

from lounging import BANK


def generate(e):
    from folds import crossings

    e.reset(seed=3)
    f = e.fabrics
    t = f.items["throw"]
    b, extent = f.bounds(e.d)
    out = []
    for k in [0, 1, 5, 15, 16]:
        rng = np.random.default_rng([1887, k])
        u = rng.uniform
        t.reset(e.m)
        n = int(np.sqrt(len(t.p)))
        row = int(rng.choice([0, 1, 9, 22, 35, 45, 46]))
        col = int(rng.choice([24, 31, 45, 46]))
        t.grab = row * n + col
        origin = t.p[t.grab].copy()
        strength = 0.55 if k < 8 else 1.0
        toward = 1 if row < 23 else -1
        offset = (
            np.array([u(-0.28, 0.1), toward * u(0.1, 0.38), u(-0.04, 0.11)]) * strength
        )
        if col <= 31:
            offset[0] = u(0.045, 0.22) * strength
        if col >= 45:
            offset[2] = u(0.07, 0.39) * strength
        for i in range(110):
            if i < 38:
                a = i / 37
                t.target[:] = (
                    origin
                    + offset * (0.5 - 0.5 * np.cos(np.pi * a))
                    + [0, 0, 0.164 * strength * np.sin(np.pi * a)]
                )
            else:
                t.grab = -1
            t.step(e.d, b, extent, f.body, f.planes)
            if t.sleep is not None:
                break
        count = crossings(t)
        assert count == 0, k
        print(
            k,
            row,
            col,
            count,
            t.p.min(0).round(3),
            t.p.max(0).round(3),
            np.linalg.norm(t.p - t.rest, axis=1).mean().round(3),
            flush=True,
        )
        out.append(t.p.copy())
    return out


def drape(e):
    from folds import crossings

    e.reset(seed=3)
    f = e.fabrics
    t = f.items["throw"]
    b, extent = f.bounds(e.d)
    out = []
    for k in [0, 2, 5, 6, 7, 9, 10, 11]:
        t.reset(e.m)
        u = np.random.default_rng([k, 378]).uniform
        n = 47
        row, col = np.meshgrid(
            np.linspace(-1, 1, n), np.linspace(0, 1, n), indexing="ij"
        )
        # Wrap the cloth over a rounded guide above the seat, then release.
        theta = row * np.pi * u(3.2, 5.6) + u(-1.3, 1.3) * col + u(-3, 3)
        wave = 0.032 * np.sin(theta) + 0.014 * np.cos(theta * 1.7)
        s = col * 1.09 - 0.55 + row * u(-0.09, 0.09) + u(-0.065, 0.044)
        a = np.clip(s / 0.10, 0, np.pi / 2)
        x = -2.234 + np.minimum(s, 0) + (0.10 + wave) * np.sin(a)
        z = 0.624 + wave + (0.10 + wave) * (np.cos(a) - 1) - np.maximum(0, s - 0.15708)
        y = -0.49 + row * 0.481 + 0.011 * np.sin(2 * theta)
        t.p[:] = np.stack([x, y, z], axis=-1).reshape(-1, 3)
        t.prev[:] = t.p
        for i in range(66):
            t.step(e.d, b, extent, f.body, f.planes)
            if t.sleep is not None:
                break
        count = crossings(t)
        assert count == 0, k
        print(
            k,
            count,
            t.p.min(0).round(3),
            t.p.max(0).round(3),
            np.linalg.norm(t.p - t.rest, axis=1).mean().round(3),
            flush=True,
        )
        out.append(t.p.copy())
    return out


# Selected after checking the released cloth for trapped corners,
# self-crossings, excess width and clearance behind the backrest.
SLIGHT = (98, 84, 69, 104, 102)
BUSY = (118, 63, 83, 101, 92, 94, 103, 100)


def gather(t, seed, wide):
    rng = np.random.default_rng([784, seed])
    u = rng.uniform
    n = t.n
    s, v = np.meshgrid(np.linspace(-0.545, 0.545, n), np.linspace(-0.605, 0.605, n))
    limit = 0.56 if wide else 0.29
    yaw = u(-limit, limit)
    x = np.cos(yaw) * s - np.sin(yaw) * v
    y = np.cos(yaw) * v + np.sin(yaw) * s
    # Gather across the span in sparse, irregular ridges
    width = u(0.48, 0.665) if wide else u(0.45, 0.58)
    height = np.zeros_like(x)
    for _ in range(rng.integers(3, 7)):
        center = u(-0.62, 0.62) + u(-0.25, 0.25) * x
        height += u(0.036, 0.11) * np.exp(-(((y - center) / u(0.042, 0.103)) ** 2))
    reach = x + (u(-0.12, 0.025) if wide else u(-0.10, 0.05))
    a = np.clip(reach / 0.15, 0, np.pi / 2)
    xp = -2.24 + np.minimum(0, reach) + (0.15 + height) * np.sin(a)
    yp = -0.48 + width * y
    zp = 0.669 + (0.15 + height) * np.cos(a) - np.maximum(0, reach - 0.15 * np.pi / 2)
    # Curl the leading corner up before it reaches the back cushion.
    back = np.maximum(-0.46 - reach, 0)
    roll = np.minimum(back / 0.1, np.pi / 2)
    xp += back - 0.1 * np.sin(roll)
    zp += 0.1 * (1 - np.cos(roll)) + np.maximum(0, back - 0.05 * np.pi)
    t.p[:] = np.stack((xp, yp, zp), axis=-1).reshape(-1, 3)
    t.prev[:] = t.p


def settle(e, seed):
    from folds import crossings

    e.reset(seed=3)
    f = e.fabrics
    t = f.items["throw"]
    b, extent = f.bounds(e.d)
    gather(t, seed, wide=seed < 90)
    for _ in range(115):
        t.step(e.d, b, extent, f.body, f.planes)
        if t.sleep is not None:
            break
    p = t.p.copy()
    p[:, 1] += -0.476 - (p[:, 1].max() + p[:, 1].min()) * 0.5
    assert not crossings(t), seed
    assert np.ptp(p[:, 1]) < 1.14, seed
    assert p[:, 0].min() > -2.851 and p[p[:, 0] < -2.25, 2].min() > 0.55, seed
    print("gather", seed, flush=True)
    return p


def save(pulls, falls, poses):
    slight = pulls[:3] + falls[:2] + [poses[k] for k in SLIGHT]
    busy = [poses[BUSY[0]]] + pulls[3:] + falls[2:]
    busy.insert(5, poses[BUSY[1]])
    busy.extend(poses[k] for k in BUSY[2:])
    np.savez_compressed(BANK, slight=slight, busy=busy)


if __name__ == "__main__":
    from run import Apartment

    with Apartment() as e:
        save(generate(e), drape(e), {k: settle(e, k) for k in SLIGHT + BUSY})
