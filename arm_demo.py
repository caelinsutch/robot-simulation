"""Verify physical grasp, lift and return for each fixed-base arm."""

import glfw
import numpy as np

from grip_demo import encoder
from realtime import snapshot


def capture(r, play, record):
    e = play.env
    robot = e.robot
    table = e.m.geom("worktop")
    top_z = e.d.geom_xpos[table.id, 2] + table.size[2]
    base = e.m.mesh("base_so101_v2" if robot == "so101" else "base_link").id
    i = np.flatnonzero((e.m.geom_dataid == base) & (e.m.geom_group == 2))[0]
    j = e.m.mesh_vertadr[base]
    pts = e.m.mesh_vert[j : j + e.m.mesh_vertnum[base]]
    bottom = (pts @ e.d.geom_xmat[i].reshape(3, 3)[2]).min() + e.d.geom_xpos[i, 2]
    print(robot, "base gap (mm)", (bottom - top_z) * 1000, flush=True)
    assert abs(bottom - top_z) < 0.00001
    out = r.ctx.simple_framebuffer(r.size)
    ff = encoder(r, robot) if record else None
    top = 0
    try:
        for tick in range(420):
            play.step()
            if play.info["pinch"]:
                top = max(top, play.info["peak"])
            if tick in (0, 150, 249, 400) or (ff and tick % 2 == 0):
                r.draw(play.camera, out)
                if tick in (0, 150, 249, 400):
                    snapshot(out, f"outputs/{robot}-{tick}.png")
                if ff and tick % 2 == 0:
                    ff.stdin.write(out.read())
                if tick == 249:
                    for k in (5, 6):
                        play.on_key(None, glfw.KEY_0 + k, 0, glfw.PRESS, 0)
                        r.draw(play.camera, out)
                        snapshot(out, f"outputs/{robot}-{play.camera.sensor}.png")
                    play.camera.preset(play.home_view)
    finally:
        if ff:
            ff.stdin.close()
            assert ff.wait() == 0
    print(robot, top, e.d.joint("object_pose").qpos[:3], play.info)
    assert play.info["success"] and not play.info["slip"]
    assert top > 0.05 and abs(e.d.joint("object_pose").qpos[2] - 0.765) < 0.003
    assert (
        not play.info["pinch"]
        and not play.info["collisions"]
        and not e.d.warning.number.any()
    )
    assert r.ctx.error == "GL_NO_ERROR"
