"""One MuJoCo model for policy rollouts, observation rendering and inspection."""

import sys
import time
from typing import ClassVar

import gymnasium as gym
import mujoco as mj
import numpy as np

from assemble import TAKU, load
from task import PickPlace


class Apartment(gym.Env):
    metadata: ClassVar[dict] = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        source=TAKU,
        render_mode=None,
        detailed=True,
        look_at_table=False,
        robot="taku",
        bench_pillow=False,
        flat=False,
    ):
        from arms import PLATFORMS

        self.marks = np.zeros((4, 4), "f")
        self.crumbs = np.empty((0, 8), "f")
        self.robot = robot
        self.humanoid = robot == "s1"
        if robot != "taku":
            source = PLATFORMS[robot]
            look_at_table = False
        self.render_mode = render_mode
        self.look_at_table = look_at_table
        self.renderer = None
        if flat and not bench_pillow:
            raise ValueError("Flat cover requires bench_pillow=True")
        if bench_pillow and not detailed:
            raise ValueError("The bench pillow requires detailed=True")
        self.flat = flat
        self.bench_pillow = bench_pillow
        self.m = m = load(source, detailed, bench_pillow)
        self.d = mj.MjData(m)
        self.jaw_gains = m.actuator_biasprm[-1, 1:3].copy()
        self.task_lights = True
        self.fabrics = None
        if detailed:
            from mug_load import MugLoads
            from receipt import Air
            from rug import PileMemory
            from textiles import Fabrics
            from traction import Traction
            from upholstery_memory import UpholsteryMemory
            from wall_controls import ROCKER

            self.rocker = m.geom(ROCKER).id
            self.upholstery = UpholsteryMemory(m)
            self.rug = PileMemory(m)

            self.traction = Traction(m)
            self.loads = MugLoads(m)

            self.receipt_air = Air(m)
            self.fabrics = Fabrics(m, flat)
        self.skip = round(0.02 / m.opt.timestep)
        assert self.skip > 0 and np.isclose(self.skip * m.opt.timestep, 0.02)
        self.names = tuple(m.actuator(i).name for i in range(m.nu))
        bounds = m.actuator_ctrlrange.copy()
        for i in np.flatnonzero(~m.actuator_ctrllimited.astype(bool)):
            j = m.actuator_trnid[i, 0]
            if self.names[i].endswith("_steering_joint"):
                bounds[i] = [-np.pi, np.pi]
            elif self.names[i] in ("left_gripper_joint", "right_gripper_joint"):
                bounds[i] = m.joint(
                    self.names[i].replace("_joint", "_rear_joint")
                ).range
            elif m.actuator_trntype[i] == mj.mjtTrn.mjTRN_JOINT and m.jnt_limited[j]:
                bounds[i] = m.jnt_range[j]
            else:
                raise ValueError(f"Provide explicit control limits for {self.names[i]}")
        self.lo, self.hi = bounds.T
        assert np.all(self.lo < self.hi)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (m.nu,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, (m.nq + m.nv + 4,), dtype=np.float32
        )
        self.block = m.geom("block").id
        self.tray = m.geom("tray").id
        self.j = m.joint("object_pose").id
        self.adr = m.jnt_dofadr[self.j]
        self.tray_body = int(m.geom_bodyid[self.tray])
        self.goal = (
            m.body_pos[self.tray_body].copy() + [0, 0, 0.035]
            if self.tray_body
            else m.geom_pos[self.tray] + [0, 0, 0.035]
        )

    def normalize(self, ctrl):
        return np.clip(2 * (ctrl - self.lo) / (self.hi - self.lo) - 1, -1, 1).astype(
            np.float32
        )

    def obs(self):
        return np.r_[self.d.qpos, self.d.qvel, self.goal, self.task.held / 25].astype(
            np.float32
        )

    def set_rain(self, amount):
        from rain import Rain

        amount = float(amount)
        if not 0 <= amount <= 1:
            raise ValueError("Rain must be between 0 and 1")
        self.rain = (
            Rain(self.rain_layout, amount, self.fabrics.items["napkin"].lib)
            if amount and self.fabrics
            else None
        )

    @property
    def clouds(self):
        return getattr(self, "_clouds", 0.0)

    @clouds.setter
    def clouds(self, amount):
        amount = float(amount)
        if not 0 <= amount <= 1:
            raise ValueError("Cloud cover must be between 0 and 1")
        self._clouds = amount

    @property
    def curtains(self):
        return getattr(self, "_curtains", 0.0)

    @curtains.setter
    def curtains(self, amount):
        amount = float(amount)
        if not 0 <= amount <= 1:
            raise ValueError("Curtain closure must be between 0 and 1")
        self._curtains = amount

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.task_lights = bool((options or {}).get("task_lights", True))
        if self.fabrics:
            self.upholstery.reset()
            self.rug.reset()
            self.traction.restore()
        mj.mj_resetDataKeyframe(self.m, self.d, self.m.key("home").id)
        sofa = bool(options and options.get("sofa"))
        if sofa and (
            self.robot != "taku"
            or not self.fabrics
            or self.bench_pillow
            or options.get("cloth")
        ):
            raise ValueError(
                "Sofa transfer requires the detailed Taku apartment without tabletop cloth"
            )
        if self.look_at_table and not sofa:
            # Camera-ready reset only. All subsequent movement uses actuators.
            for joint, initial, hold in (
                ("head_yaw_joint", -0.41, -0.46),
                ("head_pitch_joint", 0.46, 0.27),
            ):
                self.d.joint(joint).qpos[0] = initial
                self.d.ctrl[self.m.actuator(joint).id] = hold
        if self.fabrics:
            self.fabrics.reset(self.m)
        self.goal[:] = (
            self.d.joint("free_tray").qpos[:3]
            if self.tray_body
            else self.m.geom_pos[self.tray]
        ) + [0, 0, 0.035]
        self.task = PickPlace()
        self.task.reset(self.d, self.np_random)
        if self.robot != "taku" and not self.humanoid:
            self.d.joint("object_pose").qpos[:2] = [
                0.825 if self.robot == "so101" else 0.692,
                -0.235,
            ]
            self.goal[:] = self.d.joint("object_pose").qpos[:3]
        household = bool(options and options.get("household")) or (self.humanoid and self.fabrics is not None)
        if household:
            if not self.fabrics or self.bench_pillow or sofa or options.get("cloth"):
                raise ValueError(
                    "Household mode requires the detailed apartment without a transfer task"
                )
            self.fabrics.layout("taku")
        cloth = self.bench_pillow or bool(options and options.get("cloth"))
        if cloth:
            if not self.fabrics:
                raise ValueError("Cloth requires detailed=True")
            if self.bench_pillow:
                piece = self.fabrics.items["pillow3"]
                point = {
                    "taku": (0.7, -0.291),
                    "so101": (0.852, -0.235),
                    "piper": (0.692, -0.236),
                }[self.robot]
                self.d.joint("free_pillow3").qpos[:2] = point
                if self.flat:
                    self.d.joint("free_pillow3").qpos[1] -= 0.0185
                    if self.robot == "so101":
                        self.d.joint("free_pillow3").qpos[0] -= 0.078
                piece.p[:] = piece.rest + self.d.joint("free_pillow3").qpos[:3]
                piece.prev[:] = piece.p
            else:
                self.fabrics.layout(self.robot)
            from task import ClothTransfer

            self.task = ClothTransfer(
                self.fabrics.items["pillow3" if self.bench_pillow else "napkin"]
            )
        if self.robot == "piper":
            # Simulated position servo for fabric compression. Retain the stock force limits.
            gains = (-850, -14) if cloth else self.jaw_gains
            self.m.actuator_biasprm[-1, 1:3] = gains
            self.m.actuator_gainprm[-1, 0] = -gains[0]
        if sofa:
            from sofa_robot import SofaTransfer, ready

            ready(self)
            self.task = SofaTransfer(self)
            self.goal[:] = self.task.start + [0, -0.08, 0]
        from lived_in import arrange

        opts = options or {}
        level = opts.get("mess", "tidy")
        layout = opts.get("layout", seed if seed is not None else 0)
        arrange(self, level, layout)
        if household:
            from lived_in import Household, tea_break

            tea_break(self, level, layout)
            self.task = Household()
            self.goal[:] = self.d.joint("free_tray").qpos[:3]
        # Controlled pressure and transfer demonstrations use their staged starting poses.
        scattered = level != "tidy" and not sofa and not opts.get("stage_sofa")
        if scattered:
            import lounging

            lounging.scatter(self, level, layout)
            lounging.settle(self)
        amount = opts.get("curtains", 0.0)
        if amount == "random":
            amount = np.random.default_rng([layout, 832]).uniform()
        self.curtains = amount
        cover = opts.get("clouds", 0.0)
        if cover == "random":
            cover = np.random.default_rng([layout, 5829]).uniform()
        self.clouds = cover
        self.rain_layout = layout
        rate = opts.get("rain", 0.0)
        if rate == "random":
            rate = max(0., np.random.default_rng([layout, 6034]).uniform(-1, 1))
        self.set_rain(rate)
        if self.tray_body and cloth:
            self.d.joint("object_pose").qpos[:3] = self.d.joint("free_tray").qpos[
                :3
            ] + [0, 0, 0.036]
        mj.mj_forward(self.m, self.d)
        self.tray_goal = (
            self.tray_body and self.robot == "taku" and isinstance(self.task, PickPlace)
        )
        if self.tray_goal:
            self.track_tray()
        if self.fabrics:
            from footprints import Footprints
            from tea import Tea

            if scattered:
                lounging.fit_covers(self)
            if household:
                self.fabrics.settle_napkin(self.d)
            self.fabrics.settle_towel(self.d)
            self.fabrics.settle_fringe(self.d)
            serving = tray_serving = opts.get("serving", 1.0)
            if household and level != "tidy" and "serving" not in opts:
                pours = np.random.default_rng([layout, 2345])
                serving = pours.uniform(0.16 if level == "busy" else 0.5, 0.93)
                tray_serving = pours.uniform(0.34, 1.0)
            self.tea = Tea(
                self.d,
                self.fabrics.items["napkin"],
                serving,
                tray_serving=tray_serving,
                towel=self.fabrics.items["towel"],
            )
            if self.receipt_visible:
                self.tea.paper.history(level, layout, self.tea.boards)
            self.tea.tap.setting = opts.get("tap", 0.0)
            self.tea.pinch = self.fabrics.pinch
            self.tea.feet = Footprints(self.m, self.tea.cups, level, layout, self.marks)
            from pad_residue import PadResidue

            feet = self.tea.feet
            feet.pads = PadResidue(
                self.m, self.fabrics.pinch.tips, feet.tops, self.marks, feet.clean
            )
            self.traction.sync(self.d, self.tea)
            self.loads.sync(self.d, self.tea.cups)
            from crumbs import Fragments

            self.fragments = Fragments(self) if self.crumbs.size else None
        return self.obs(), {
            "mess": level,
            "layout": layout,
            "curtains": self.curtains,
            "clouds": self.clouds,
            "rain": self.rain.rate if self.rain else 0.0,
        }

    def track_tray(self):
        b = self.d.body(self.tray_body)
        self.goal[:] = b.xpos + 0.035 * b.xmat[2::3]

    def step(self, action):
        a = np.asarray(action)
        if a.shape != (self.m.nu,) or not np.isfinite(a).all():
            raise ValueError("Expected a finite action per actuator")
        d = self.d
        d.ctrl[:] = self.lo + (0.5 + 0.5 * np.clip(a, -1, 1)) * (self.hi - self.lo)
        if self.fabrics:
            wet_contact = self.traction.sync(d, self.tea)
            start = self.fabrics.seat_start
            force = d.qfrc_applied[start : start + 60]
            saved = d.qfrc_applied.copy()
            self.receipt_air.apply(self.m, d)
            self.tea.paper.apply(self.m, d)
            self.tea.tap.drive(d)
            self.tea.tap.apply(self.m, d)
            self.tea.tray.apply(self.m, d)
            for board in self.tea.boards:
                board.apply(self.m, d)
            self.tea.spoon.weight(self.m, d)
            self.upholstery.apply(d)
            load, support = self.fabrics.seat_load(
                d.qpos[self.upholstery.positions[:60]]
            )
            load, support = self.fabrics.throw_feedback(self.m, d, load, support)
            force += load
            pinch = self.fabrics.pinch
            pinch.support = pinch.contact_z = 0.0
            base = d.qfrc_applied.copy()
            d.qfrc_applied += pinch.force
        sampled = 0
        attached = self.fabrics and pinch.piece is not None and pinch.piece.body
        backed = self.fabrics.backed_throw(self.m, d) if self.fabrics else None
        pressure = np.zeros(len(backed.points)) if backed is not None else None
        rubbing = self.fabrics and self.tea.feet.pads.nearby(d)
        floating = self.fabrics and any(
            cup.volume and np.linalg.norm(d.body(cup.name).xpos - d.body("cube").xpos) < 0.14
            for cup in self.tea.cups
        )
        if attached or (self.fabrics and wet_contact) or backed is not None or rubbing or floating:
            # Resolve the attachment and moving ceramic contacts in short
            # intervals between consecutive 50 Hz liquid updates.
            for i in range(0, self.skip, 4):
                if i and attached:
                    mj.mj_fwdPosition(self.m, d)
                    pinch.feedback(d)
                    d.qfrc_applied[:] = base + pinch.force
                if i and wet_contact and self.traction.moving(d):
                    # Sample contact and pose together before advancing the
                    # Cartesian transforms to the new integration boundary.
                    self.tea.feet.step(d, (i - sampled) * self.m.opt.timestep)
                    sampled = i
                    # mj_step leaves Cartesian poses one integration step behind.
                    if not attached:
                        mj.mj_kinematics(self.m, d)
                    self.traction.sync(d, self.tea)
                count = min(4, self.skip - i)
                if backed is not None:
                    if i:
                        mj.mj_forward(self.m, d)
                    d.qfrc_applied[:] = base + pinch.force
                    pressure += self.fabrics.support_throw(self.m, d, backed) * (
                        count / self.skip
                    )
                if floating:
                    import block_water

                    if i and not attached and backed is None:
                        mj.mj_fwdPosition(self.m, d)
                    if backed is None:
                        d.qfrc_applied[:] = base + pinch.force
                    for cup in self.tea.cups:
                        block_water.apply(self.m, d, cup)
                mj.mj_step(self.m, d, nstep=count)
                if rubbing:
                    self.tea.feet.pads.step(d, count * self.m.opt.timestep)
                if attached and pinch.piece is not None:
                    normal = pinch.normal_support(d)
                    pinch.support += (pinch.pull_z + normal) * count / self.skip
                    pinch.contact_z += normal * count / self.skip
        else:
            mj.mj_step(self.m, d, nstep=self.skip)
        if self.fabrics:
            d.qfrc_applied[:] = saved
        mj.mj_forward(self.m, d)
        if self.fabrics:
            from wall_controls import press

            self.task_lights = press(self.m, d, self.rocker, self.task_lights)
            if self.note_flex is not None:
                self.note_flex.step(
                    float(d.joint("doorChillR").qvel[0]),
                    self.skip * self.m.opt.timestep,
                )
            if self.rain is not None:
                self.rain.step()
            self.rug.advance(d, 0.02)
            if backed is not None and pressure.any():
                # The same patch that carried the pillow leaves a pressure
                # print on the cushion, even through the intervening throw.
                points, cells = backed.points, backed.cells
                on = pressure > 0
                pads, locations, forces = support
                support = (
                    np.r_[pads, cells[on] // 20],
                    np.vstack([locations, points[on]]),
                    np.r_[forces, pressure[on]],
                )
            self.upholstery.advance(d, self.fabrics.items["throw"].p, 0.02, support)
            self.fabrics.press_folds(backed, pressure)
            self.fabrics.step(d)
            self.tea.tap.step(self.m, d, self.tea)
            self.tea.step(d, foot_dt=(self.skip - sampled) * self.m.opt.timestep)
            if self.fragments is not None:
                self.fragments.step(self)
            self.loads.sync(d, self.tea.cups)
        if self.tray_goal:
            self.track_tray()
        result = self.task.score(self)
        return self.obs(), *result

    def render(self, camera="task"):
        if self.renderer is None:
            self.renderer = mj.Renderer(self.m, height=360, width=640)
        self.renderer.update_scene(self.d, camera=camera)
        return self.renderer.render().copy()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


def check(env):
    from gymnasium.utils.env_checker import check_env

    check_env(env, skip_render_check=True)
    first, _ = env.reset(seed=3)
    again, _ = env.reset(seed=3)
    np.testing.assert_array_equal(first, again)
    from furnishing import FOAM_COUNT

    assert env.m.nu == 31 and env.m.jnt_qposadr[env.j] + 7 == 47
    import receipt
    from appliances import JOINTS
    from canopy import COUNTS
    from joinery import check as check_joinery
    from joinery import parts
    from planters import LEAVES

    check_joinery(env)
    assert env.m.nq == 47 + 4 + FOAM_COUNT + 72 + 2 * (
        LEAVES + sum(COUNTS.values())
    ) + receipt.COUNT - 1 + len(parts()[0]) + len(JOINTS) + 7 * sum(
        env.m.joint(i).name.startswith("free_") for i in range(env.j + 1, env.m.njnt)
    )
    action = env.normalize(env.d.ctrl)
    np.testing.assert_allclose(
        env.lo + (0.5 + 0.5 * action) * (env.hi - env.lo), env.d.ctrl, atol=1e-5
    )
    # Drop the block only in the test, then verify physical support.
    env.d.joint("object_pose").qpos[2] += 0.08
    for _ in range(50):
        obs, _, done, _, _ = env.step(action)
        assert np.isfinite(obs).all() and not done
    assert abs(env.d.geom_xpos[env.block, 2] - 0.765) < 0.003
    assert any(
        {c.geom1, c.geom2} == {env.block, env.m.geom("worktop").id}
        for c in env.d.contact
    )
    env.reset(seed=3)
    # Side inspection views cut through these walls. Dynamics must not.
    for name, axis, sign, boundary, along in [
        ("east_wall", 0, 1, 3.45, -0.54),
        ("south_wall", 1, -1, 2.95, 0.6),
        ("entry_door", 0, 1, 3.396, 0.79),
        ("window_pane", 0, -1, 3.32, -0.38),
    ]:
        cube = env.d.joint("object_pose")
        cube.qpos[axis] = sign * (boundary - 0.065)
        cube.qpos[1 - axis] = along
        cube.qpos[2] = 1.46
        cube.qvel[axis] = sign * 1.2
        hit = False
        for _ in range(5):
            env.step(action)
            hit |= any(
                {c.geom1, c.geom2} == {env.block, env.m.geom(name).id}
                for c in env.d.contact
            )
            assert sign * cube.qpos[axis] < boundary - 0.021, name
        assert hit, name
        env.reset(seed=3)
    # A falling cube must enter the visible recess and rest on the basin.
    env.d.joint("object_pose").qpos[:3] = [0.09, 2.53, 1.09]
    for _ in range(40):
        env.step(action)
    assert abs(env.d.geom_xpos[env.block, 2] - 0.786) < 0.003
    assert any(
        {c.geom1, c.geom2} == {env.block, env.m.geom("basin_floor").id}
        for c in env.d.contact
    )
    env.reset(seed=3)
    env.d.joint("object_pose").qpos[:3] = env.goal + [0, 0, 0.02]
    for _ in range(80):
        _, reward, done, _, info = env.step(action)
        if done:
            break
    assert info["placement"] and not done and reward == 0.0
    # Exercise compliant furniture independently of the GPU preview.
    from cushions import drop
    from furnishing import COLS, ROWS

    env.reset(seed=3)
    seat = int(env.m.jnt_qposadr[env.m.joint("seat2_0_0").id])
    # A loose pillow loads the seat even before the ball touches it.
    # Compare every cell to the same recovery pose with that weight present.
    seat_grid = env.d.qpos[seat : seat + ROWS * COLS]
    idle = env.normalize(env.d.ctrl.copy())
    for _ in range(60):
        env.step(idle)
    resting = seat_grid.copy()
    assert 0 < resting.max() < 0.012
    env.reset(seed=3)
    pressure = []
    recovery = []
    for tick, (_, ctrl) in enumerate(drop(env)):
        env.step(env.normalize(ctrl))
        pressure.append(max(seat_grid))
        recovery.append(np.max(abs(seat_grid - resting)))
        if tick == 120:
            break
    assert 0.06 < max(pressure) < 0.10
    assert 0.03 < np.mean(pressure[70:85]) < 0.07
    assert max(recovery[100:]) < 0.004
    for k in range(5):
        assert abs(env.d.body(f"plate{k}").xpos[2] - (0.947 + 0.014 * k)) < 0.006
    env.reset(seed=3)
    back = env.d.body("back1_2_2")
    back.xfrc_applied[0] = -40
    for _ in range(20):
        env.step(action)
    assert 0.04 < env.d.joint("back1_2_2").qpos[0] < 0.08
    back.xfrc_applied[0] = 0
    for _ in range(20):
        env.step(action)
    assert abs(env.d.joint("back1_2_2").qpos[0]) < 0.004
    assert not env.d.warning.number.any()
    env.reset(seed=3)
    print(
        "Reset, action mapping, drop, contact, tray, walls, glazing, basin, plates, cabinets and upholstery checks passed."
    )


if __name__ == "__main__":
    env = Apartment()
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    if mode == "check":
        check(env)
    elif mode in ("view", "demo"):
        import mujoco.viewer

        env.reset(seed=3)
        with mujoco.viewer.launch_passive(env.m, env.d) as v:
            v.cam.lookat[:] = [-0.42, 0.14, 1.04]
            v.cam.distance = 3.98
            v.cam.azimuth = 138
            v.cam.elevation = -6
            if mode == "demo":
                from expert import motion

                controls = motion(env)
            while v.is_running():
                start = time.monotonic()
                with v.lock():
                    command = env.d.ctrl
                    if mode == "demo":
                        _, command = next(controls, (None, command))
                    env.step(env.normalize(command))
                v.sync()
                time.sleep(max(0, 0.02 - time.monotonic() + start))
    else:
        raise SystemExit("Use check, view or demo")
