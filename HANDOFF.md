# Habitat | Local agent handoff

**First deliverable** — Show Dyna Taku physically lifting a cube from a table and releasing it into a tray in a furnished MuJoCo apartment. Return a video, repeatable commands, and a score across randomized starts. Then use the same scene to collect demonstrations and evaluate a learned policy.

Work in the folder containing this file. Implement the first three milestones now. Continue into data collection and learning as resources allow. Report concrete blockers and keep making progress on independent work. Keep all runs local by default. No hardware actuation, paid compute, or public uploads are needed.

## What you have

The [reference video](https://x.com/_varunnair/status/2136039837715333182) names MuJoCo and Dyna Robotics. The exact robot revision, policy, checkpoint and training pipeline are unknown. This project chooses [Dyna's public Taku model](https://github.com/dyna-robotics/dyna_robot_description/tree/1b36030524aedffa25f19126f51ee24f8b252d89/dyna_taku) as a starting point. The user wants a fictional apartment and interchangeable robots. Use one native MuJoCo scene for viewing, data and evaluation. Leave Three.js out.

**Status** — Python syntax, XML composition with the upstream robot description and archive integrity were checked. The authoring environment could not install MuJoCo. Nobody has verified model compilation, reachability, camera framing, contact stability or task success. There are no demos, learned weights or fine-tuning scripts yet. Treat every target below as proposed, not measured.

| File | Purpose |
| --- | --- |
| setup.sh | Downloads the pinned robot and meshes. Creates a venv, installs packages and runs checks. |
| apartment.xml | Room, static colliders, two external cameras, table, tray and free cube. |
| assemble.py | Adds room elements and seven cube pose coordinates to Taku's home state. Writes next to the robot XML for relative asset resolution. |
| run.py | Gymnasium environment, passive viewer and initial tests. |
| README.md | Original interface notes and quick start. |

## 1 · Get a defensible baseline

From the extracted Habitat directory, use Git and Python 3.11 or 3.12. On macOS, verify which python3 the script will use. If needed, prepend the selected interpreter's directory or change the venv line to python3.12. Run the following in order.

```sh
python3 --version
git --version
sh setup.sh
git -C vendor rev-parse HEAD
.venv/bin/python -m pip freeze > requirements.lock
.venv/bin/python run.py check
.venv/bin/mjpython run.py view
```

On Linux launch the viewer with .venv/bin/python instead. Keep headless stepping independent of graphics. If rendering fails, diagnose graphics separately and continue the physics tests. Record OS, processor, GPU, memory, Python, package versions and the actual Dyna revision. Keep vendor, .venv, raw episodes, video and checkpoints out of Git.

- Verify the pinned commit is 1b36030524aedffa25f19126f51ee24f8b252d89. Inspect missing mesh paths and any Git LFS pointers before changing XML. Preserve the upstream collision meshes, tendons and gains.
- Compile Taku's own scene first if the merged model fails. Compare every robot joint name, home value and actuator against the standalone model. Expect 31 controls, 47 generalized positions including the cube, and a 1 ms physics step. Confirm 20 substeps per 50 Hz action.
- Dump the actuator index, name, transmission, physical units, bounds and home command to a manifest. Test small positive and negative commands individually from home. Check steering wrap, wheel velocity signs and both finger gaps. A normalized zero vector may move the robot.
- Run 10 seconds of home control. Inspect base drift, undesired contacts, joint saturation, finite state and solver warnings. Render both cameras at reset. Verify that the gripper, cube and tray are visible in the task view.
- Run the supplied check. It drops a cube onto the table and initializes another above the tray. Those are component tests. Add negative tests for a dropped cube, a cube on the rim, a cube still held, and a timeout. Verify observation repeatability and rollout repeatability for fixed seeds.

**Exit** — Fresh installation produces a passing check log, control manifest, two labeled camera frames and a stable home rollout. Report any mismatch with expected dimensions instead of disabling assertions.

## 2 · Prove a real grasp

Use a deterministic privileged-state controller as the first demonstrator. The reference task is a right-arm pick and place. Hold the other arm, head, waist and steering at home and command zero wheel velocity. Keep the base physically simulated. Measure drift.

1. Inspect Taku's right front and rear fingertip frames and pad geometry. Define a tool center at the pinch midpoint and verify the approach axis by rendering axes. Measure maximum opening against the 50 mm cube. If it cannot fit, document a smaller object as a new task version.
2. Check inverse kinematics for pregrasp, grasp, lift and placement at the center and corners of the reset region. Use a scratch data instance for IK. Start with damped least squares, joint limits and bounded target changes. Inspect table and torso collisions. If needed adjust table placement or the waist preset and record why.
3. Command the live model through actuators only. Open, approach from above, lower, close, confirm opposing pad contacts, lift at least 8 cm, transit, lower, release and retract. Allow each transition to time out and log its failure reason. Never write live cube poses after reset, weld the object, or force robot joint states during a scored rollout.
4. Add a task metric that remembers the lift. Require an actual grasp, lift, release and 25 consecutive settled control steps on the tray. The starter metric permits pushing the cube onto the tray. Log the original placement metric separately. Track drop, slip, reach failure, timeout and collisions.
5. Save a real-time overview video and synchronized task view from the same successful rollout. Overlay the seed, controller stage and elapsed time in postprocessing only. Preserve clean training frames.

**Exit** — One uncut success on seed 3, then at least 18 successes on development seeds 0–19 with the existing ±4 cm reset variation and 15 second horizon. Log every trial. If performance falls short, show the dominant failure mode and fix it before scaling data.

## 3 · Make the apartment reusable

Separate the scene, robot adapter, task, controller and recorder into modules with a single simulation step. Change the assembly path so parallel workers never write the same generated XML concurrently. Preserve relative asset resolution and test two simultaneous environments.

- Put model path, base transform, home state, joint and actuator names, limits, tool frames, gripper conversion, cameras and control rate in the Taku adapter. Keep object resets and scoring in the task.
- Use a common command such as a bounded tool pose delta plus gripper opening. Specify metres, radians, coordinate frame, rotation convention and command timing. Keep raw low-level controls for exact replay. Robot-specific IK and limits belong in the adapter.
- Confirm a second compatible MJCF arm can load, reset, reach and render using the same task code. A tabletop arm may need a mount. State any scene changes and whether it actually completes the task. Reuse of a policy across robots requires separate evaluation.
- Improve the apartment in the same MJCF with warm lighting, wood flooring, textile materials, kitchen details and believable scale. Separate decorative geometry from simple physical colliders. Recheck camera visibility, collisions and success after visual edits. Measure steps per second with rendering on and off.

**Exit** — One documented robot selection command, one task definition, a Taku regression test and a clear capability report for the second robot. No duplicate viewer scene.

## 4 · Collect replayable training data

Start with 10 pilot episodes. Store one directory per episode containing a manifest, numeric trajectory and timestamped frames. Record observations before the action and include the final observation. Save applied commands after clipping, rewards, termination, truncation and contact events. Record model and scene hashes, random seed, initial simulation state, camera calibration, control rate, controller version and action schema. Include controller state when required for replay.

- Use seeds 100–599 for training, 1000–1049 for validation and 2000–2099 for final testing. Keep all frames from an episode in one split. Never tune on final seeds.
- Replay from the initial state using recorded controls on the same engine and model. Check the final outcome and report maximum cube and joint error over time. Investigate divergence before collecting more.
- Measure disk usage and throughput on the pilot. At 50 Hz, two raw 640 × 360 RGB cameras consume about 1 GB for a 15 second episode. Use compressed images or lower camera cadence with explicit timestamps. Scale to 100 successful demonstrations first. Keep failures labeled separately.
- The starter state includes the cube's true pose, goal and success counter. Keep these available for the expert and metrics only when training a vision policy. The supplied cameras are external. Add calibrated head or wrist views if required by the target policy.

**Exit** — Ten reproducible pilot replays, versioned dataset schema, split manifest and a measured storage estimate. Verify sample alignment visually before the larger run.

## 5 · Fine-tune and evaluate

First identify the intended pretrained checkpoint, access rights, training code, supported embodiment, camera names and order, image preprocessing, proprioception, action dimensions, control frequency, normalization and action chunk length. Document the mapping to Taku. Do not silently pad incompatible action vectors. If no suitable checkpoint is available, train a small behavior-cloning baseline from scratch and clearly label it. Continue collecting useful trajectories without waiting for weights.

1. Evaluate the starting policy on validation seeds. Verify that denormalizing a stored action reproduces the original actuator command. Overfit a few trajectories as a pipeline test before any long run.
2. Train with fixed configuration, saved normalization statistics, seeds, optimizer state and resumable checkpoints. Select the checkpoint using closed-loop validation success. Track offline loss as a diagnostic.
3. Freeze the configuration. Compare the expert, starting policy and adapted policy on the same 100 held-out starts. Report success counts, lift rate, drops, collisions, median completion time among successes, inference latency and failure videos. Repeat with modest lighting and object-position shifts as a separately labeled stress test.
4. Only after reliable tabletop manipulation, add a movable cup, a second pickup location, then navigation to a sink. Treat cloth folding as a separate simulation and control project.

## Return to Caelin

Include the exact setup, test, demo, record, replay and evaluation commands that actually ran. Attach a short video, results table with denominators, failure examples, changed files, machine details and outstanding issues. State which behavior comes from the expert and which comes from a learned policy. If blocked, include the failing command, first actionable error, attempted fixes and smallest remaining dependency. Do not report fine-tuning as complete without a starting checkpoint and measured before-and-after rollouts.
