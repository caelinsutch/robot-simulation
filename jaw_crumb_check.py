"""Prescribe a rigid displacement of each hand, using its actual reset orientation."""

import numpy as np

from run import Apartment


def check(e):
    e.reset(seed=3, options={"layout": 18, "mess": "busy"})
    f = e.fragments
    d = e.d
    original = f.state.copy()
    for hand in e.fabrics.pinch.tips:
        ids = f.pads[np.isin(e.m.geom_bodyid[f.pads], e.m.geom_bodyid[hand])]
        assert len(ids) >= 2
        home = d.geom_xpos[ids].copy()
        # Find the support point of the lowest primitive on this hand.
        low = []
        for i in ids:
            R = d.geom_xmat[i].reshape(3, 3)
            size = e.m.geom_size[i]
            if size[2]:
                off = R @ (-size * np.sign(R[2]))
            else:
                off = -size[1] * np.sign(R[2, 2]) * R[:, 2] - [0, 0, size[0]]
            low.append(d.geom_xpos[i] + off)
        point = min(low, key=lambda p: p[2])
        for lift in (0.004, 0.0001):
            f.state[:] = original
            # Isolate a test strip on bare walnut. The other 25 stay in the kitchen.
            f.state[:25, :2] = np.array(
                [
                    [0.91 + i * 0.005, 0.085 + j * 0.005]
                    for i in range(5)
                    for j in range(-2, 3)
                ]
            )
            before = f.state.copy()
            d.geom_xpos[ids] = home - point + [0.881, 0.085, 0.74 + lift]
            f.poses(d)
            for _ in range(40):
                d.geom_xpos[ids, 0] += 0.0018
                f.step(e)
            delta = np.linalg.norm(f.state[:25, :2] - before[:25, :2], axis=1)
            print(e.robot, hand, lift, (delta > 0.001).sum(), delta.max(), flush=True)
            np.testing.assert_allclose(f.state[25:], before[25:], atol=0.00001)
            if lift > 0.001:
                assert delta.max() < 0.00001
            else:
                assert 0.002 < delta.max() < 0.075
            d.geom_xpos[ids] = home
    f.state[:] = original
    f.poses(d)


def tip_test(e):
    """Isolate a pair of actual tip primitives from the rest of the hand."""
    d = e.d
    f = e.fragments
    saved = d.geom_xpos.copy(), d.geom_xmat.copy()
    initial = f.state.copy()
    index = initial[:25, 6].argmax()
    r = initial[index, 6]
    for hand in e.fabrics.pinch.tips:
        size = e.m.geom_size[hand[0]]
        if size[2]:
            # PiPER's 5 mm narrow dimension faces the opposite finger.
            rotation = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
            radius = size[2]
            height = size[1] + 0.0001
        else:
            # Rounded jaws with the capsule's long axis across the flake.
            rotation = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
            radius = size[0]
            height = radius + 0.0001
        for strain, wet in [(0.15, 0), (0.045, 0), (0.045, 1), (-0.15, 0)]:
            f.state[:] = initial
            row = f.state[index]
            row[:3] = [0.91, 0.085, 0.74]
            row[8] = wet
            d.geom_xpos[f.pads, 2] = 1.5
            d.geom_xmat[hand] = rotation.ravel()
            heights = []
            for i in range(67):
                half = r * (1 - strain) + 0.006 * (
                    1 - np.clip(i / 10, 0, 1) + np.clip((i - 43) / 6, 0, 1)
                )
                lift = 0.032 * np.clip((i - 14) / 24, 0, 1)
                for sign, tip in zip((-1, 1), hand, strict=True):
                    d.geom_xpos[tip] = [
                        0.91,
                        0.085 + sign * (half + radius),
                        0.74 + height + lift,
                    ]
                if i == 0:
                    f.poses(d)
                f.step(e)
                heights.append(row[2] - 0.74)
            print(e.robot, hand, strain, wet, round(float(heights[42]), 5), flush=True)
            if strain > 0 and not wet:
                assert heights[42] > 0.030
            else:
                assert max(heights) < 0.002
            assert abs(heights[-1]) < 0.000001
    d.geom_xpos[:], d.geom_xmat[:] = saved
    f.state[:] = initial
    f.poses(d)


if __name__ == "__main__":
    for robot in ("taku", "piper", "so101"):
        with Apartment(robot=robot, look_at_table=True) as e:
            check(e)
            tip_test(e)
