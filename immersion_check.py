"""Bench checks with prescribed immersion depth and lateral acceleration."""

import mujoco as mj
import numpy as np

from flatware import shell
from immersion import steel
from run import Apartment
from spoonful import CENTER, FULL
from tea import DT, UP, fraction


def check(e):
    v, f = shell()
    a, b, c = v.reshape(-1, 3)[f].transpose(1, 0, 2)
    exact = np.sum(a * np.cross(b, c)) / 6
    sampled = steel()[1].sum()
    print("steel mL, mesh and quadrature", 1.0e6 * exact, 1.0e6 * sampled, flush=True)
    np.testing.assert_allclose(sampled, exact, rtol=0.005)
    for index in range(2):
        e.reset(seed=3)
        m, d = e.m, e.d
        s = e.tea.spoon
        cup = e.tea.cups[index]
        joint = d.joint("free_teaspoon")
        joint.qpos[3:] = [1, 0, 0, 0]
        center = d.body(cup.name).xpos.copy()
        surface = center + UP * (cup.level - 1.045) * cup.r
        volumes = []
        for h in np.linspace(0.005, -0.012, 35):
            joint.qpos[:3] = surface - CENTER + UP * h
            mj.mj_forward(m, d)
            s.immersion.update(d, e.tea.cups, s)
            volumes.append(cup.displaced)
        print(cup.name, "immersed mL", volumes[-1] * 1e6, flush=True)
        assert (
            not volumes[0] and volumes[-1] > 1.0e-6 and min(np.diff(volumes)) >= -1e-12
        )
        s.weight(m, d)
        forces = []
        torques = []
        for name in ("teaspoon", cup.name):
            b = d.body(name)
            i = m.joint("free_" + name).dofadr[0]
            forces.append(d.qfrc_applied[i : i + 3])
            torques.append(
                b.xmat.reshape(3, 3) @ d.qfrc_applied[i + 3 : i + 6]
                + np.cross(b.xpos, forces[-1])
            )
        np.testing.assert_allclose(forces[0], 9810 * volumes[-1] * UP)
        np.testing.assert_allclose(forces[0] + forces[1], 0, atol=1e-12)
        np.testing.assert_allclose(torques[0] + torques[1], 0, atol=1e-12)
        old = cup.level
        cup.step(d, e.tea.emit)
        assert cup.level > old
        np.testing.assert_allclose(
            fraction(cup.level, 1.0) * cup.capacity,
            cup.volume + cup.displaced,
            atol=2e-8,
        )
        print("level rise mm", 1000 * cup.r * (cup.level - old), flush=True)
        joint.qpos[:3] += UP * 0.2
        mj.mj_forward(m, d)
        s.immersion.update(d, e.tea.cups, s)
        cup.step(d, e.tea.emit)
        assert not cup.displaced and abs(cup.level - old) < 5e-5
    # Prescribe the local velocity history of a horizontal spoon. Steady
    # acceleration gives a predictable long-term free-surface slope.
    e.reset(seed=3)
    s = e.tea.spoon
    s.volume = FULL * 0.12
    j = e.d.joint("free_teaspoon")
    j.qpos[3:] = [1, 0, 0, 0]
    j.qpos[2] += 1
    mj.mj_forward(e.m, e.d)
    for i in range(51):
        j.qvel[0] = i * DT * 1.5
        s.step(e.d, e.tea)
    tilt = s.normal[0] / s.normal[2]
    np.testing.assert_allclose(tilt, 1.5 / 9.81, atol=0.0001)
    assert abs(s.com[0] - CENTER[0]) > 0.003
    assert abs(s.volume / FULL - 0.12) < 1e-10
    for _ in range(80):
        s.step(e.d, e.tea)
    print("accelerating, settled slope", tilt, s.normal[0])
    assert abs(s.normal[0]) < 1.0e-6
    # A hard lateral start actually spills, without rotating the spoon.
    for i in range(10):
        j.qvel[0] += DT * 8
        s.step(e.d, e.tea)
    assert e.tea.air and s.volume < FULL * 0.04
    np.testing.assert_allclose(s.volume + sum(p[2] for p in e.tea.air), FULL * 0.12)


if __name__ == "__main__":
    with Apartment(look_at_table=True) as e:
        check(e)
