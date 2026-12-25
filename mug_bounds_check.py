"""Check the loaded collision tree against exhaustive contact detection."""

import mujoco as mj
import numpy as np

from run import Apartment


def check(e):
    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    m, d = e.m, e.d
    # The loaded counter mug previously became unstable at 2.715 s.
    # Exercise the live slosh, body updates and collision path past that point.
    action = e.normalize(d.ctrl)
    cups = [d.body(c.name) for c in e.tea.cups]
    origin = np.array([b.xpos.copy() for b in cups])
    drift = 0.0
    for _ in range(155):
        e.step(action)
        offsets = np.array([b.xpos for b in cups]) - origin
        drift = max(drift, np.linalg.norm(offsets[:, :2], axis=1).max())
        assert min(b.xmat[8] for b in cups) > 0.999
        assert not d.warning.number.any()
    print("Maximum horizontal drift (mm)", drift * 1000)
    assert drift < 0.001
    e.reset(seed=3, options={"mess": "busy", "layout": 18})
    flags = m.opt.disableflags

    def contacts(body):
        mj.mj_forward(m, d)
        return {
            tuple(sorted(c.geom)) for c in d.contact if body in m.geom_bodyid[c.geom]
        }

    for cup in e.tea.cups:
        body = m.body(cup.name).id
        q = d.joint("free_" + cup.name).qpos
        plane = 0.74 if cup.name == "cup" else 0.94
        start = q.copy()
        # The foot ring is level. Tilt the liquid independently as in slosh.
        q[2] = plane + 1.04 * cup.r - 0.00008
        for fill in (1.0, 0.7, 0.3, 0.02, 0.0):
            for angle in np.arange(8) * np.pi / 4:
                q[3:] = np.cos(angle / 2), 0, 0, np.sin(angle / 2)
                mj.mj_forward(m, d)
                cup.volume = cup.initial * fill
                slope = 0.28 * np.sin(3 * angle)
                cup.normal = np.array([np.sin(slope), 0, np.cos(slope)])
                cup.level = cup.solve_level(cup.normal[2])
                e.loads.sync(d, [cup])
                fast = contacts(body)
                try:
                    m.opt.disableflags = flags | mj.mjtDisableBit.mjDSBL_MIDPHASE
                    all_pairs = contacts(body)
                finally:
                    m.opt.disableflags = flags
                feet = {m.geom(f"{cup.name}_foot_{k}").id for k in range(6)}
                assert feet.issubset({i for pair in all_pairs for i in pair})
                assert fast == all_pairs, (cup.name, fill, angle, fast ^ all_pairs)
        q[:] = start
        nodes, dry = e.loads.bounds[body]
        np.testing.assert_array_equal(m.bvh_aabb[nodes], dry)
        print(cup.name, "40 loaded and dry poses matched exhaustive collision checks")


if __name__ == "__main__":
    with Apartment(robot="so101") as e:
        check(e)
