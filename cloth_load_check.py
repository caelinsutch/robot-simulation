"""Suspend the napkin at known material coordinates and compare force to weight."""

import numpy as np

from run import Apartment


def measure(e, weights, water):
    e.reset(seed=3, options={"cloth": True})
    cloth = e.fabrics.items["napkin"]
    fluid = e.tea.linens["napkin"]
    if water:
        # Saturate one side more than the other while keeping the
        # suspended mass constant throughout the force measurement.
        fluid.water[:, :32] = water * 1.0e-6 / (64 * 32)
        assert fluid.water.max() <= fluid.capacity
        fluid.update_load()
    expected = (cloth.dry_mass + water * 0.001) * 9.81
    np.testing.assert_allclose(cloth.mass * 9.81, expected)
    cloth.p[:] += np.array([0, 0, 1.35]) - cloth.p.mean(0)
    cloth.prev[:] = cloth.p
    ids = cloth.tri[
        np.linalg.norm(cloth.p[cloth.tri].mean(1) - cloth.p.mean(0), axis=1).argmin()
    ]
    cloth.grab = int(ids[0])
    w = np.array(weights, "f")
    cloth.patch = ids, w
    cloth.target[:] = w @ cloth.p[ids]
    boxes, ext = e.fabrics.bounds(e.d)

    def step():
        cloth.step(e.d, boxes[:0], ext[:0], e.fabrics.body[:0], e.fabrics.planes)
        return cloth.reaction.copy()

    samples = np.array([step() for _ in range(230)])
    mean = samples[-60:].mean(0)
    print(w, water, "mL | expected", expected, "N | measured", mean, flush=True)
    np.testing.assert_allclose(mean, [0, 0, -expected], atol=0.003)
    assert np.std(samples[-60:, 2]) < 0.003
    # Bring a horizontal support up under the folds without moving the grip.
    plate = np.array([[0, 0, 0, 0.3, 0.3, 0.02, *np.eye(3).ravel(), 0, 0]], "f")
    heights = np.linspace(cloth.p[:, 2].min() - 0.01, cloth.target[2] - 0.10, 90)
    supported = []
    for z in np.r_[heights, np.full(80, heights[-1])]:
        plate[0, 2] = z - 0.02
        cloth.step(e.d, plate, plate[:, 3:6], np.zeros(1, int), e.fabrics.planes)
        supported.append(-cloth.reaction[2])
    resting = np.mean(supported[-40:])
    print("Partially supported (N)", resting, flush=True)
    assert 0 < resting < 0.75 * expected
    assert np.min(cloth.p[:, 2]) >= heights[-1]
    # Release the grip and remove the support.
    cloth.patch = None
    cloth.grab = -1
    np.testing.assert_array_equal(step(), np.zeros(3))
    return mean


if __name__ == "__main__":
    with Apartment(look_at_table=True) as env:
        for volume in (0, 12):
            vertex = measure(env, [1, 0, 0], volume)
            interior = measure(env, [0.30, 0.35, 0.35], volume)
            np.testing.assert_allclose(vertex, interior, atol=0.003)
