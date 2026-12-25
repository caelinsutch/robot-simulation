import json

import numpy as np

from expert import motion
from run import Apartment


def trial(e, seed, policy=motion, record=None):
    e.reset(seed=seed)
    drift = 0.0
    for stage, u in policy(e):
        if record:
            record(e, stage, u)
        _, _, done, timeout, info = e.step(e.normalize(u))
        drift = max(drift, float(np.linalg.norm(e.d.qpos[:2])))
        if done or timeout:
            break
    reason = (
        "success"
        if info["success"]
        else "drop"
        if info["fallen"]
        else "reach"
        if not info["grasp"]
        else "slip"
        if info["slip"]
        else "timeout"
    )
    return dict(
        seed=seed, seconds=e.task.steps / 50, drift=drift, result=reason, **info
    )


if __name__ == "__main__":
    e = Apartment()
    for seed in range(20):
        print(json.dumps(trial(e, seed)), flush=True)
