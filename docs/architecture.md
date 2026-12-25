# Technical guide

[Habitat](../README.md) · [Controls and experiments](reference.md) · [Validation](#validation) · [Asset credits](#asset-credits)

Habitat couples a rigid-body simulation to smaller models for cloth, upholstery, water and surface wear. A useful example is a wet napkin. Its moisture field changes both the rendered color of the weave and the mass the gripper has to support. A dried mark can remain visible after the extra water mass is gone.

## Runtime specifications

The following values come from loading each standard detailed apartment in MuJoCo 3.3.7. The optional tabletop pillow adds bodies and joints. Counts include the room, the robot and the world body.

| Robot | Actuators | Rigid step | Steps per action | Bodies | Geometries | Position / velocity dimensions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dyna Taku | 31 | 1 ms | 20 | 494 | 3,994 | 1,287 / 1,190 |
| SO-101 | 6 | 1 ms | 20 | 461 | 3,862 | 1,253 / 1,157 |
| AgileX PiPER | 7 | 1 ms | 20 | 462 | 3,900 | 1,255 / 1,159 |
| Astribot S1 | 26 | 2 ms | 10 | 582 | 3,966 | 1,370 / 1,273 |

The control rate is **50 Hz in simulation time**. Rendering speed depends on hardware, resolution and scene complexity. A video encoded at 25 fps can show every second control step at normal speed or every step at half speed.

| Component | Implementation |
| --- | --- |
| Runtime | Python 3.12.10, Gymnasium 1.2.2, MuJoCo 3.3.7, NumPy 2.5.5 |
| Cloth solver | C++17 shared library compiled locally on first use |
| Viewer | GLFW, ModernGL and GLSL using an OpenGL 4.1 context |
| Sensor output | 640 × 480 RGB, 8 bits per channel, top row first |
| Precomputed lighting | Six directional irradiance samples at each of 15,750 points |
| Offline tools | Blender 4.3 / Cycles for the presentation scene, Embree for lighting bakes, ffmpeg for recordings |

The [dependency lock](../requirements.lock) covers the live simulator. The [offline build instructions](reference.md#rebuild-the-renders) describe the extra tools. The viewer loads the baked assets directly.

## One control step

1. **Build the scene.** At load time, [assemble.py](../assemble.py) combines a robot description, [apartment.xml](../apartment.xml) and the generated furnishings. At reset, [lived_in.py](../lived_in.py) places props and initializes wear from the layout number. The room settles selected loose items before the first observation.
2. **Apply controls.** [Apartment.step](../run.py) maps one normalized value in `[-1, 1]` per actuator to that model’s control range. MuJoCo advances 20 ms. During grasps, moving wet contacts or block immersion, the loop refreshes relevant forces in batches of at most four rigid steps.
3. **Update flexible surfaces and liquid.** The simulator reads the new body poses, advances the textile and liquid models, updates debris and synchronizes mug loads. Some of those loads affect the next rigid step. This ordering introduces a finite delay between subsystems.
4. **Observe.** [VisionApartment](../vision.py) draws each selected camera from the same simulation state. It reuses shadow maps after the first view. Reading another camera does not advance time.

## What the robot sees

| Robot ID | Default sensor pair | Other sensor keys |
| --- | --- | --- |
| `taku` | `head`, `wrist` | `head_right`, `wrist_left` |
| `so101` | `bench`, `wrist` | — |
| `piper` | `bench`, `wrist` | — |
| `s1` | `head`, `wrist` | `left` for the left wrist |

Each camera returns a `uint8` array shaped `(480, 640, 3)`. The `float32` vector in `obs["joints"]` contains robot joint positions followed by velocities. It excludes the free base pose, household props and task goal. A passive joint can contribute to the observation without having an actuator.

Use [the camera example](../README.md#read-a-camera-frame) for RGB. The base `Apartment` environment instead returns simulation state, including the goal. Its `render()` method uses MuJoCo’s stock renderer. Use `VisionApartment` to get the viewer’s shading and lighting.

### Light transport

| Direct window light | With diffuse bounce | Evening |
| --- | --- | --- |
| ![Window light alone](media/direct.png) | ![Indirect daylight on the same scene](media/gpu0.png) | ![Evening practical lights](media/night.png) |

[daylight.py](../daylight.py) traces diffuse paths through the static room. The live renderer samples the resulting field by world position and surface orientation. Eight window depth views estimate sky visibility across the opening. Dynamic shadow maps, local occlusion and reflected views respond to moving objects. The [shader sources](../shaders) implement the material and lighting passes.

The bake cannot capture every change to a room full of loose objects. Screen-space effects lose information at the edge of the image. Sensor views disable cinematic blur and vignetting. The desktop bench cameras and PiPER wrist mount are virtual additions.

## Contact and materials

| System | What changes physically | Approximation |
| --- | --- | --- |
| [Cloth](../textiles.py) and [pinch](../pinch.py) | Opposing jaws compress a patch of fabric. Grip forces feed back into the robot. Wet yarns carry extra mass. | The napkin uses a 17 × 17 grid and the kitchen towel a 21 × 21 grid. Individual threads are shaded. |
| [Sofa](../furnishing.py) | Three seats and three backrests compress and recover through springs and coupled tendons. | Each panel has 20 moving contact cells. The cover interpolates between them. |
| [Tea](../tea.py) and [immersion](../block_water.py) | Fill level, overflow, buoyancy, drag and mug mass respond to the moving block. | A tilted free surface drives the force model. The short impact wave and bubbles are visual effects. |
| [Wicking](../wicking.py) and [drying](../drying.py) | Two 64 × 64 moisture fields track uptake on the napkin and towel. Evaporation removes water mass. | Absorption, drying and stain response use estimated rates. |
| [Astribot S1](../humanoids.py) | Wheel rollers and gripper joints move under actuator control. Housing contact shapes interact with the room. | The adapter adds convex contacts and corrects the head camera orientation. The reach uses prescribed targets. |

## Validation

Run these commands from the repository root after setup. A graphical session is required for camera checks.

| Command | Evidence |
| --- | --- |
| `.venv/bin/python run.py check` | Reset behavior, action mapping, contact, room boundaries, tray placement and cushion recovery |
| `.venv/bin/python household_check.py` | Layout checks, support contacts, replay and viewer transitions for the three transfer robots |
| `.venv/bin/python cloth_load_check.py` | Dry and wet cloth support forces against expected weight |
| `.venv/bin/python float_check.py` | Displaced volume, reaction forces, wetting, drying and a kitchen mug drop |
| `.venv/bin/python humanoid_check.py` | S1 image dimensions, encoder data and repeat rendering of the same state |

These are regression checks inside the simulation. The scripted transfers use known placements and can access simulator state. Friction, compliance, absorbency and camera appearance have not been calibrated against a matching physical apartment.

## Asset credits

- [Dyna Taku](https://github.com/dyna-robotics/dyna_robot_description/tree/1b36030524aedffa25f19126f51ee24f8b252d89/dyna_taku) is a pinned submodule. [Apache 2.0 notice](../assets/DYNA-LICENSE.txt)
- SO-101 and PiPER come from a [pinned MuJoCo Menagerie revision](https://github.com/google-deepmind/mujoco_menagerie/tree/0b8773ab17a2472e819ac366cd9f73d4df352435). [SO-101 license](../assets/arms/robotstudio_so101/LICENSE) · [PiPER license](../assets/arms/agilex_piper/LICENSE)
- [Astribot S1 sources and adaptations](../assets/humanoids/README.md) · [Apache 2.0 license](../assets/humanoids/astribot/LICENSE)
- [Room asset credits](reference.md#asset-sources) list the Poly Haven models, materials, HDR panoramas and Art Institute of Chicago artwork.
