# Habitat

A furnished apartment for robot manipulation in MuJoCo. Set the table, spill some tea, then watch from the robot’s wrist as it picks up the wet napkin.

[![Dyna Taku at the worktable, with window light falling across the sofa and kitchen](docs/media/clouds/room-0.png)](docs/media/Realtime.mp4)

**[Watch the live viewer](docs/media/Realtime.mp4)** · [Compare three robot cameras](docs/media/Robot-Cameras.mp4) · [Technical guide](docs/architecture.md) · [Controls and experiments](docs/reference.md#explore)

## Try it

Tested on Apple silicon with Python 3.12.10. You’ll need Git, a C++17 compiler and a graphical session with OpenGL 4.1 for the viewer. On macOS, the Xcode Command Line Tools supply the compiler.

```sh
git clone --recurse-submodules https://github.com/caelinsutch/robot-simulation.git
cd robot-simulation
sh setup.sh
.venv/bin/python realtime.py --household --mess busy --layout 37
```

Setup creates a virtual environment, installs the [pinned dependencies](requirements.lock), and runs the physics checks. Allow several minutes for the first run. On macOS you can also double-click **Explore Habitat.command** after cloning.

**Start at the table.** Press **T** to frame it, **5** for the robot’s view, and **6** for its wrist. Use **M** to shuffle the room or **Shift-M** to change the amount of clutter while keeping the layout number. Press **E** to reset that scene.

## What changes when you interact

| [A grasp from the room](docs/media/load/final/piper-hold.png) | [The same lift from the wrist](docs/media/load/final/piper-wrist.png) |
| :--- | :--- |
| ![PiPER lifting a napkin by a gathered fold](docs/media/load/final/piper-hold.png) | ![The cloth between PiPER’s gripper pads](docs/media/load/final/piper-wrist.png) |

- **Spill and lift.** Press **Shift-G** on Taku, SO-101 or PiPER. A scripted spill wets one part of the napkin. The water adds mass where it soaks in, changing the load on the gripper. [Watch the transfer](docs/media/Wicking-piper.mp4)
- **Move a pillow.** Press **J** to switch to Taku at the sofa. The arms support the filling through the cover. The seat decompresses as the pillow comes up. [Watch the two-arm lift](docs/media/Taku-Sofa.mp4)
- **Change the light.** Pause with **Space** and toggle indirect light with **B**. Draw the curtains with **V** or switch to evening with **D**. The robot cameras use the same lighting as the viewer. [Compare the lighting](docs/reference.md#light-and-weather)

## Choose a robot

Press **Tab** to switch, or pass the robot ID to `--robot`. Use the arrow keys to select and move individual actuators on the desktop arms and S1.

| Robot | ID | Press **R** | Cameras |
| --- | --- | --- | --- |
| Dyna Taku | `taku` | Place a cube in the tray | Stereo head and both wrists |
| SO-101 | `so101` | Lift a cube and return it to the table | Bench and wrist |
| AgileX PiPER | `piper` | Lift a cube and return it to the table | Bench and wrist |
| Astribot S1 | `s1` | Reach over the table and cycle the gripper | Head and both wrists |

The demos use scripted controls and known starting poses. The S1 supports [driving and reaching](docs/reference.md#astribot-s1-at-the-table). The cloth and pillow transfer scripts cover the other three robots.

## How it works

MuJoCo solves rigid contacts, joints and actuators. A C++ solver handles cloth, and smaller models track liquid motion, absorption and surface marks. Every **20 ms of simulated time**, the environment updates these systems and exposes the result through Gymnasium. The live OpenGL renderer reads the same poses and deformed surfaces for the viewer and the **640 × 480 RGB cameras**.

| [A folded corner](docs/media/corners/busy-37.png) | [A block entering tea](docs/media/floating/tea-8.png) | [Rain on the glass](docs/media/rain/wide.png) |
| :--- | :--- | :--- |
| ![Turned napkin corner casting shade onto the lower layer](docs/media/corners/busy-37.png) | ![Maple block submerged in tea with bubbles at the rim](docs/media/floating/tea-8.png) | ![Rain droplets on the window behind the sofa](docs/media/rain/wide.png) |

The project explores contact, lighting and visual observations. Material parameters are estimates. The demonstrations show simulated behavior and do not establish real-world robot performance.

### Read a camera frame

Run this with `.venv/bin/python` from the project root in a graphical session.

```python
from vision import VisionApartment

with VisionApartment(robot="taku", sensors=("head", "wrist")) as env:
    obs, _ = env.reset(seed=3, options={
        "household": True, "mess": "busy", "layout": 37,
    })
    hold = env.unwrapped.normalize(env.unwrapped.d.ctrl)
    obs, reward, terminated, truncated, info = env.step(hold)
    print(obs["head"].shape, obs["wrist"].shape, obs["joints"].shape)
```

For Taku this prints `(480, 640, 3) (480, 640, 3) (66,)`. For physics without a window, use [`Apartment`](run.py) directly.

## Go deeper

- [Technical guide](docs/architecture.md) — model sizes, simulation timing, contact, camera data and limitations
- [Experiment reference](docs/reference.md) — controls, scene variations, recordings and reproducible checks
- [Rebuild the renders](docs/reference.md#rebuild-the-renders) — offline Blender workflow and [packed scene](docs/media/Habitat.blend)
- [Asset credits](docs/architecture.md#asset-credits) — robot descriptions, licenses, scans and artwork
