# Habitat

A daylight and evening apartment for Dyna Taku, SO-101, AgileX PiPER and Astribot S1. The working directory holds the simulation, the Cycles lighting and furnishing pass, and the mesh export for the interactive viewer.

## Astribot S1 at the table

[Astribot S1 reach](docs/media/humanoids/s1.mp4) · [S1 head camera](docs/media/humanoids/s1-rgb-head.png)

Press **Tab** to cycle through Taku, SO-101, PiPER and S1. The S1 opens in exploration mode. To start directly at the recorded layout, run this command.

```sh
.venv/bin/python realtime.py --robot s1 --mess busy --layout 37
```

Press **R** to reset and reach over the table with the right arm. **E** resets to rest. **4** frames the robot, **5** shows the head camera, **6** the right wrist and **7** the left wrist. Left and right arrows select actuators. Up and down change the target. Hold Shift for smaller adjustments. On S1 hold **Z** to drive forward or **Shift-Z** to reverse. Hold comma or period to turn left or right. Add Shift to move sideways. Releasing the drive key commands zero wheel velocity.

S1 rolls on its own wheels and can open and close its grippers. The reach is a scripted sequence of joint targets. The cube, napkin and pillow transfer demos remain specific to the original three robots. See [model sources and adaptations](assets/humanoids/README.md).

Use `VisionApartment(robot="s1", sensors=("head", "wrist", "left"))`. Each RGB image is 640 × 480. Run `.venv/bin/python humanoid_check.py` to check all three S1 cameras and repeated rendering. Add `--check` or `--movie --width 1280` to the viewer command to test or record the motion.

## Explore

Double-click **Explore Habitat.command** on this Mac to open the live apartment. The launcher opens with the robot at rest and tea on the tray. Press **T** for the table or **5** for a camera view. On Taku, SO-101 and PiPER press **R** to start the cube demo and **E** to return to exploration.

| Input | Action |
| --- | --- |
| Tab / Shift-Tab | Switch robot and reset the room. Loading meshes takes a few seconds. |
| Left / Right | Choose an actuator on a desktop arm or humanoid |
| Up / Down | Move the joint or gripper, with Shift for finer steps |
| G | Run a napkin transfer with the selected robot |
| Shift-G | Spill tea onto the napkin, then lift and move it with the selected robot |
| Shift-H | Pick up a smooth pillow off center, without a prepared tuck |
| H | Load or replay the small pillow transfer. Tab keeps this scene between the three transfer robots. |
| J | Switch to Taku and move a full-size pillow with both arms from a staged sofa pose |
| P | Press the loose pillow with a guided 5 kg ball |
| Drag | Orbit the current target |
| Shift-drag or right-drag | Pan |
| Scroll | Zoom the lens |
| 1, 2, 3, 4 | Wide, sofa, kitchen, gripper |
| 5, 6, 7, 8 | Taku head and wrist pairs. On desktop arms use 5 for bench and 6 for wrist |
| Shift-D | Fade between clear, partly cloudy and overcast daylight |
| Shift-W | Switch between dry and rain-covered glass |
| W | Inspect the window, then press D to compare the same view at dusk |
| O | Look across the stools toward the table |
| T / Y | Inspect the table or kitchen counter |
| Shift-T | Reset to busy layout 7 and sweep a dried cup ring with the current robot in the standard apartment |
| Shift-Y | Inspect the glass cooktop |
| Q / Shift-Q | Face the entry or inspect the lever up close |
| L / Shift-L | Inspect the tabletop books or the kitchen cookbooks |
| M | Shuffle the layout and restart the current demo in the same view |
| Shift-M | Cycle through tidy, slight and busy at the same layout number |
| K | Inspect the sink and faucet |
| I | Reset to busy layout 18 with a used plate under the tap. Shift-K starts or stops the water. |
| Shift-K | Toggle the faucet and resume simulation |
| U / Shift-U | Toggle the kitchen light strips or look at the wall rocker |
| F | Inspect the refrigerator |
| Shift-F | Hold the robot position and open or close both refrigerator doors and the freezer drawer |
| 9, 0 | Kitchen storage, blanket close-up |
| S / Shift-S | Reset to busy layout 7 and dip the teaspoon. S tips tea onto the table. Shift-S pours it back. |
| Shift-Option-drag a cup or plate | Drag up to lift, then sideways to pour. Return toward the start to set it down. |
| Option-drag a door or drawer | Drag down to open and up to close |
| Option-drag a plant leaf | Bend it at the base and release to let it spring back |
| Option-drag fabric | Lift a patch of the throw or pick up a pillow |
| Shift-Option-drag a pillow | Pull on the cover while leaving the filling free to settle |
| C | Reset and drop a 5 kg medicine ball on the sofa twice |
| Option-drag on upholstery | Press and brush across one seat cushion or backrest |
| Option-drag | Move a loose prop in the camera plane, then release it |
| X / Shift-X | Preview one / twelve more hours of drying on spilled tea and fabric |
| V / Shift-V | Draw or open the curtains in half-window steps, wrapping at the ends |
| D | Toggle daylight and evening |
| N or Shift-N | Dishes or pantry view |
| A or Shift-A | Counter beside the vases or the vase pair |
| Shift-Option-drag a tin lid | Lift vertically, then move sideways |
| B | Toggle local bounce, baked daylight and moving sunlight reflectors |
| Space | Pause or resume, replay after the end |
| E | Reset the current layout for free exploration with tea on the tray |
| R | Reset the apartment and restart the cube demo |
| Esc | Close |

[Tea for two](docs/media/household/taku-table.png) · [Slight clutter](docs/media/household/taku-slight.png) · [Tray detail](docs/media/household/taku-tray.png) · [Basket](docs/media/household/taku-basket.png) · [Taku RGB observation](docs/media/household/taku-observation.png) · [SO-101](docs/media/household/so101-camera.png) · [PiPER](docs/media/household/piper-camera.png)

The launcher starts with slight clutter and shows the layout number in the title. Press **M** for a new layout or **Shift-M** to cycle through clutter levels. Switching robots preserves exploration mode and the layout. For a specific scene run `.venv/bin/python realtime.py --household --mess busy --layout 18`. Omit `--household` for the original demo.

Exploration moves the cube into the wicker basket and the kitchen mug and teaspoon onto the loose tray. A lemon joins them in some layouts. The napkin, mug handles, spoon angle and tea levels vary with the layout. Use `--serving 0.5` to set both mugs to half a serving. All objects remain interactive. The liner catches spills and the tray carries the liquid as it moves.

[Folded corner](docs/media/corners/busy-37.png) · [Opposite corner](docs/media/corners/busy-18.png) · [Slight curl](docs/media/corners/slight-3.png) · [Taku camera](docs/media/corners/taku.png) · [SO-101 camera](docs/media/corners/so101.png) · [PiPER camera](docs/media/corners/piper.png)

In exploration, some slight layouts and most busy layouts start with a turned-back napkin corner. Try **busy layout 37**. The layout selects the corner, fold angle, depth and radius. The cloth settles on the table before the first frame and remains free to move. Each face of the napkin and kitchen towel receives diffuse shade from nearby folds. The napkin transfer task keeps its original starting shape.

Run `.venv/bin/python corner_check.py` to sample the gap between turned tips and the underlying fabric across 200 napkin starts on fixed supports, then render six household layouts. The gap check samples downward-facing vertices against the lower surface and does not guarantee separation during arbitrary grabs. Run `.venv/bin/python corner_check.py --cameras` to compare layout 37 with the corner turned and flat in each robot's first RGB sensor and check reset replay.

For `Apartment` or `VisionApartment` use `env.reset(seed=3, options={"household": True, "mess": "busy", "layout": 18})`. Exploration has zero reward and no task termination or timeout. Python resets default to the original tidy task. Run `.venv/bin/python household_check.py` to check initial rigid overlaps in 100 arrangements per robot, exercise mode changes, verify mug, fruit, spoon and cube support in busy layout 18 and render the table.

[Sofa, tidy](docs/media/lounge/tidy-3.png) · [Slight, 7](docs/media/lounge/slight-7.png) · [Busy, 2](docs/media/lounge/busy-2.png) · [Busy, 31](docs/media/lounge/busy-31.png)

Press **2** for the sofa. **M** changes the drape, pillow positions and angles along with the rest of the apartment. **Shift-M** cycles the level. In busy layouts a plain pillow can lie face up and the patterned pillow can turn on its side. The throw has 10 slight and 16 busy starting shapes. Each numbered block of 10 slight or 16 busy layouts shuffles through all its shapes once, with no consecutive repeats across blocks. Half the shapes start with a diagonal drop over the seat. Irregular gathers and a curled corner give the cloth an uneven overhang as it settles under gravity. Each layout shifts the throw within the gap between pillows. Gravity and contact continue from those starting shapes. Tidy, the two-arm transfer and the guided ball demos retain their staged sofa poses. Use `stage_sofa=True` in reset options to keep the staged sofa while varying the rest of the room.

[Before settling](docs/media/lounge/before-18.png) · [Loaded seat, same layout](docs/media/lounge/busy-18.png)

In slight and busy layouts, a separate MuJoCo model runs up to two seconds of gravity on the three pillows and the sofa before the first observation. It uses the apartment’s filling, foam, armrests and contact settings. The covers then conform to the compressed filling. The robot, clock and other objects stay at reset. The last 64 poses are cached. The springs carry the estimated weight of the draped throw during settling. The cloth then conforms to the loaded cushions. The throw does not carry pillow weight during this step.

The 820 g throw transfers weight along strips of fabric toward the fringe. A fold shares weight between its nearest seat contacts, while a raised strip transfers its load sideways through the weave. A hanging hem presses on the front edge. Nodes resting on the rug and weight assigned to a held vertex are excluded from seat pressure. This is a static load estimate updated at 50 Hz. Rapid motion and tension around other obstacles can give different reactions in real cloth. The seat pressure map uses the same reactions as the springs.

Run `.venv/bin/python lounge_check.py --print` to compare [the draped throw](docs/media/lounge/draped.png), [the pile with the throw hidden](docs/media/lounge/print.png) and [the same surface without a pressure print](docs/media/lounge/unpressed.png). Hiding the throw holds the spring shapes fixed for this diagnostic.

[Watch the pillow land and the blanket pull](docs/media/Throw-contact.mp4) · [Loaded fold](docs/media/lounge/contact-28.png) · [Pull](docs/media/lounge/contact-58.png) · [Released](docs/media/lounge/contact-88.png)

During playback the throw pushes back on the three full-size pillows. Every four rigid steps, each sample within the seat footprint and near the top of the foam can support one convex filling section. A damped spring pushes on the filling and the underlying seat cell in opposite directions. Slip relative to the moving yarn resists sliding. The spring load presses the pile beneath the throw and compresses the folds themselves. The 50 Hz pressure field spreads along neighboring yarns on the material grid. Each 5 ms textile substep allows up to 1.35 mm of extra downward travel before applying stretch and contact constraints. A second layer separation pass protects compressed folds during pulls. The cloth solver returns additional contact forces and torques at 50 Hz with an impulse limit. This approximates vertical support over the seat using the current fold height. It does not resolve tension throughout the weave or detect every unsupported arch, and the coefficients have not been fitted to physical fabric.

Run `.venv/bin/python throw_contact_check.py --movie` for a scripted drop, diagonal pull and release. The test checks the throw for self-intersections at each of 90 steps. Use `--control` for the same landing with cloth motion feedback disabled from the start of the pull, then `--compare` to compare the saved trajectories. After rendering, run `--compression` to replay the drop with local fold compression disabled. It compares the mean height of the pillow center and the highest throw vertex in the final 200 ms before the pull. In busy layout 18 the pillow center settled 24.4 mm lower and the highest fold dropped 26.6 mm. Use `--balance` to check vertical reaction balance with all three robots. The pull uses a prescribed cloth vertex, independent of the gripper.

[Earlier crown](docs/media/lounge/full-crown.png) · [Lower crown](docs/media/lounge/contact-28.png) · [Contact from the side](docs/media/lounge/contact-side.png) · [Taku head camera](docs/media/lounge/crown-head.png)

The middle pillow and patterned pillow have flatter centers. The left pillow retains its fuller insert for the guided compression demo. The same profile generates their collision hulls, cover offsets from the filling, and visible panels. The rolled throw has two visible surfaces, normally 9 mm apart, with a thicker rounded edge and tassels anchored at the centerline. Close folds reduce the visible thickness locally. Render smoothing leaves the physical mesh unchanged. Run `.venv/bin/python fringe_check.py --surfaces` to check the 26 stored poses for closed edges, layer spacing, attachment and visible shell intersections. These checks cover the stored shapes, not every possible deformation in motion.

[Without local shade](docs/media/lounge/unshaded.png) · [With local shade](docs/media/lounge/shaded.png)

The renderer estimates how much indirect light each pillow and the throw block from each other within 95 mm. Each frame uses the moving triangles and the receiving surface normals. The direct daylight shadow pass is unchanged. Run `.venv/bin/python fold_shadow_check.py` to render both lighting conditions at identical poses and check the effect on the image.

[Previous drape](docs/media/fringe/final-sofa-18.png) · [Gathered, same layout](docs/media/fringe/diagonal-sofa-18.png) · [Raised corner](docs/media/fringe/diagonal-sofa-31.png) · [Before fringe contact](docs/media/fringe/diagonal-hem-18.png) · [Settled fringe](docs/media/fringe/contact-hem-18.png) · [Lift and release](docs/media/Throw-fringe.mp4)

Option-drag the fabric just above the fringe. The 92 knots along the hanging edge follow the interpolated cloth mesh. Each has seven flexible links with four twisted plies sharing the same path. The chains respond to gravity, drag against the rug, and contact with neighboring bundles, folds of the throw and rigid obstacles. Before the first observation the simulator settles the fringe for 24 damped steps while holding the rest of the room still. During movement it resolves contacts three times per 20 ms frame. The folded cloth uses the solver triangles, and rigid shapes use the same contact geometry as the blanket. Each bundle has a shared centerline and an estimated contact envelope around the four plies. Individual fibers can still overlap and fast motions can pass through thin folds between samples. The fringe does not push back on the throw or furniture or support independent grasps. The physical blanket mass remains 820 g.

Run `.venv/bin/python fringe_contact_check.py` to check initial positions across all 26 layouts and repeat the settling pass. It counts pairs of free centerline samples from distinct bundles less than 3 mm apart. It also raises a folded sheet and a box under the fringe and measures the lowest rendered vertices above the supports. The controlled test includes a free-hanging comparison and a narrower sheet with exposed edges.

Run `.venv/bin/python fringe_check.py contact` for matched room and fabric views. Use `--movie` to pull a node with the same cloth grab constraint used by the viewer and compare motion with and without rendering. The checks cover hem attachment, link lengths, floor clearance and replay.

Run `.venv/bin/python lounge_check.py` for 500 initial placements, throw self-intersection checks and matched views with loaded seat and cover checks. Use `--drapes` to step every throw pose for one second with the rigid supports held at reset, measure movement and check for crossings at three points. Add `--robots` to compare busy layout 18 between robot scenes or `--settle` to sample for cover crossings during the first 1.7 seconds of five busy layouts. Rebuild the saved throw poses with `.venv/bin/python sofa_layout.py`.

[Table](docs/media/Table-busy.png) · [Water rings and napkin](docs/media/Detail-busy.png) · [Kitchen](docs/media/linen/kitchen-18.png) · [Robot cameras, tidy and busy](docs/media/Layout-Cameras.png)

[Crumbs beside the mug](docs/media/Crumbs.png) · [Walnut end grain](docs/media/Walnut.png) · [Kitchen counter](docs/media/Counter-Detail.png)

[Counter before](docs/media/stone/before-wide.png) · [After](docs/media/stone/after-wide.png) · [Cut edge](docs/media/stone/after-edge.png) · [Daylight](docs/media/stone/after-side.png) · [Cabinet lights on](docs/media/stone/after-lit.png) · [Off](docs/media/stone/after-unlit.png) · [Taku head](docs/media/stone/after-head.png)

The stone uses a procedural quartzite pattern in world space. Veins and mineral flecks cross the front bevel and continue around the sink cutout. Shading follows the 6 mm front radius. The lowest millimetre of each moving peel scan locates a narrow contact shadow. The collision meshes are unchanged. When the counter is visible, a 2500 × 360 reflected view captures nearby objects. A wet patch reflects a sharper image than dry stone. The renderer approximates curved liquid edges and does not trace further reflections within that view.

Run `.venv/bin/python stone_check.py` to check the reflection projection, peel clearance, task lighting and image change in a 19 mL patch of water. The check places the water and an empty mug directly, moves the mug sideways and stages Taku facing the counter. Compare the [wet patch](docs/media/stone/after-wet.png) and [same patch after moving the mug](docs/media/stone/after-moved.png).

[Taku before](docs/media/timber/before-head.png) · [Taku after](docs/media/timber/busy-head.png) · [Walnut grain](docs/media/timber/busy-figure.png) · [Wide view](docs/media/timber/busy-wide.png)

The five walnut boards meet flush along four glue lines with a rounded perimeter. The grain bends around knots and small splits. Close views resolve fine pores that follow the scanned grain. Their relief and tint fade separately as the camera pulls back. These details affect reflected light and stay in place across layouts. Run `.venv/bin/python timber_check.py` for joint checks and the busy layout views. The table has four legs and four collision-enabled apron rails. A continuous, level collision surface spans the fine joints. Small scratches and worn finish stay fixed as you shuffle. Each slight layout scatters eight small crumbs per surface, busy scatters 25 and tidy clears them. These cast shadows and appear in RGB images. The feet of upright mugs and plates push loose crumbs aside. A napkin or dish towel drags them along the surface. Spreading tea carries and darkens them. Fragments pushed off the edge fall under gravity.

[Walnut in Taku’s head camera](docs/media/timber/reflected-head.png) · [Mug and water](docs/media/walnut/wide.png) · [Dry finish](docs/media/walnut/dry.png) · [Water reflecting the mug](docs/media/walnut/wet.png) · [Mug moved aside](docs/media/walnut/moved.png)

The viewer and robot RGB cameras reflect the current room in the walnut finish and spills. A 592 × 1248 off-axis pass from below the tabletop records color and hit height. Nearby reflections stay sharper at contact. Blur varies with grain, wear, angle and wetness. The optical model assumes a flat table and approximates curved liquid edges by shifting the reflected image. A table in view costs one additional scene pass. Run `.venv/bin/python walnut_check.py` to check projection, reflected hit height and the image change when an empty mug moves above the crop. The test places 10 mL of water directly on the table and prescribes the mug positions.

Run `.venv/bin/python crumb_check.py` for replay, floor, tea and contact tests. Add `--movie` for a [close-up of a mug sliding through crumbs](docs/media/Crumb-sweep.mp4). The demo applies an external force to the mug. The plate and wipe tests prescribe motion. The fragment model in crumbs.h uses one-way contact with circular feet and sampled cloth points, approximate friction and radial film flow. It does not model tumbling, crushing, absorption volume or forces back onto other objects. The darker tint persists after drying.

[Old crust geometry](docs/media/jaw-crumbs/before.png) · [New crust](docs/media/jaw-crumbs/grip-0.png) · [PiPER closing](docs/media/jaw-crumbs/grip-17.png) · [Gathered crumbs](docs/media/jaw-crumbs/grip-34.png)

Gripper pads and rounded tips push crumbs sideways on contact. The solver interpolates the hand’s collision boxes, spheres and capsules over eight substeps. It skips mesh-only surfaces. A crumb has a small square footprint against a box and a circular footprint against a rounded tip. Irregular crust edges, browning and local contact shadows follow the flakes. Opposing pads on the same hand can lift a flake. Compression limits the friction available to carry its weight. The rendered shell narrows to fit the gap and recovers after release. An open jaw, excessive acceleration or too little pressure lets the crumb fall. The model assumes roughly horizontal closing and gives up on an intact grip above 65% compression. Stiffness and friction are estimates. The stain value permanently reduces finger friction, even after drying.

[PiPER lifts and releases a crumb at half speed](docs/media/Crumb-lift.mp4) · [Held](docs/media/jaw-crumbs/lift-72.png) · [Falling](docs/media/jaw-crumbs/lift-78.png) · [After release](docs/media/jaw-crumbs/lift-100.png)

Run `.venv/bin/python crumb_lift.py --movie` for a staged PiPER test. The script prescribes joint positions through a 41 mm lift and a 31 mm transfer. The crumb moves freely throughout. It also repeats the motion with a loose pinch and a gap wider than the crumb. The test compares the live visual fingertips to the box contact plane at every waypoint.

Run `.venv/bin/python jaw_crumb_check.py` to compare a low sweep to a 4 mm clearance pass with each hand. The test translates collision shapes at their reset orientations. Separate lift checks isolate a pair of tip primitives for each hand, align the tips horizontally, and compare stained and clean flakes at the same compression. Run `.venv/bin/python pinch_crumb_view.py --movie` for the [PiPER close and release at half speed](docs/media/Gather-crumbs.mp4). It stages the flakes and prescribes the robot joint positions.

The arrangements change the positions of physical cups, books, fruit, plant, dishes and drawers. The napkin appears during exploration and the napkin task. The layout number determines the napkin’s pressed folds, puckered seams and turned corner. The solver lets those creases flatten under a load and spring back after release. Fine threads, dried water rings and residue are shading details. Marks stay on the surface as props move. These layouts apply to the detailed simulation and live renderer. The saved Blender presentation stays fixed.

[Mineral ring](docs/media/timber/mineral-residue.png) · [Dried tea](docs/media/timber/amber-residue.png) · [Table from Taku](docs/media/timber/amber-head.png)

[Water residue after a cup slides](docs/media/timber/streaks-residue.png) · [Tea residue](docs/media/timber/tea-slide-residue.png) · [Robot view](docs/media/timber/streaks-head.png)

Old cup marks vary in color and sheen with their position. Dried tea darkens the open grain and leaves a broken edge. Water leaves a pale deposit. The droplets follow the direction the cup shifted. The simulated prior spill spreads into an uneven patch beside the ring. A second drying line and fine wipe streaks vary with the layout. Faint fingertip smears beside the old cup positions change the sheen of walnut and stone. Both surfaces use the existing wipe mask. These fingertip patterns represent previous use. Live robot pads can disturb them and drag residue from the old cup rings. This is a visual estimate of residue, independent of the liquid currently in a mug. The timber check also compares a fully cleared wipe mask against a zero-radius ring from the same camera position. This isolates the shader from the cloth motion.

During simulation, a sliding jaw in loaded MuJoCo contact can lift and redeposit dry residue within the same cup mark on the table or counter. Within reach of a mark, the model samples force and tangential speed on the jaw collision surfaces every four physics steps (4 ms). Separate corners of a box pad carry separate amounts. A stationary pad leaves the mark alone. A moving cloth also removes the transferred streak. A small bounce can interrupt deposition for up to 32 ms without losing the residue. A lift over 1 mm, separation over 9 mm or a longer break clears the carried amount.

This is an optical approximation on a 3.75 mm grid. It estimates the available residue from the radius and strength of the old ring, so pickup can differ from the exact broken arcs in the shader. No liquid enters the pad and no dirt travels between surfaces. The transfer coefficients have no hardware calibration.

Use **Shift-T** in the standard apartment for the arm-driven demonstration. Press **6** for the wrist camera. **Space** pauses, resumes or replays a finished sweep. The demonstration resets to busy layout 7. Taku pulls across the ring near the mug. SO-101 and PiPER rotate toward the mark beside the tray. The scripted paths use known scene positions. They are specific to this layout and have only been tested in simulation.

Run `.venv/bin/python pad_sweep.py taku` or substitute `so101` or `piper`. The check drives the installed arm through the apartment action interface, verifies contact and residue transfer followed by release, and saves views and a CSV under `outputs/pads`. Each row samples normal load and fingertip positions at the end of a 20 ms control interval. The trail column sums the optical coverage grid. Contact forces between samples can differ.

[Taku contact](docs/media/pads/taku-sweep-contact.png) · [Taku wrist](docs/media/pads/taku-sweep-wrist.png) · [SO-101 wrist](docs/media/pads/so101-sweep-wrist.png) · [PiPER wrist](docs/media/pads/piper-sweep-wrist.png)

Run `.venv/bin/python pad_residue_check.py` for Taku, SO-101 and PiPER. This prescribes the path of an isolated fingertip using each robot’s collision shape. It checks hovering, stationary pressure, downstream transfer, independence of other marks, dry wiping and reset. The renderer check uses the resulting table mask in the apartment. It does not exercise arm reach.

[Before contact](docs/media/pads/piper-before.png) · [PiPER pad stroke](docs/media/pads/piper-after.png) · [Taku tip stroke](docs/media/pads/taku-after.png) · [SO-101 tip stroke](docs/media/pads/so101-after.png)

[Dry tea](docs/media/timber/tea-fine-residue.png) · [Cleared surface](docs/media/timber/tea-fine-clean.png) · [Mineral ring](docs/media/timber/mineral-fine-residue.png) · [Knot detail](docs/media/timber/mineral-fine-detail.png) · [Head camera](docs/media/timber/mineral-fine-head.png)

Run `.venv/bin/python timber_check.py mineral` for layout 18 or `.venv/bin/python timber_check.py amber --layout 7`.

[Breakfast](docs/media/flatware/breakfast.png) · [Evening](docs/media/flatware/evening.png) · [Teaspoon beside the mug](docs/media/flatware/7.png) · [Used plate](docs/media/flatware/18.png) · [Taku](docs/media/flatware/taku.png) · [SO-101](docs/media/flatware/so101.png) · [PiPER](docs/media/flatware/piper.png)

Option-drag the teaspoon to lift it. Try busy layout 7 on the table or busy layout 18 on the kitchen counter. Slight layouts and odd-numbered busy layouts set it beside the table mug. Even-numbered busy layouts put it on the top dish of the second stack. Tidy keeps it on the stacked plates. The 142 mm spoon has an estimated mass of 31 g. Fifteen convex sections approximate the curved steel. Three contact patches push crumbs under the bowl and handle. Room reflections use probes and the contact shadow is approximate.

[Watch the dip and pour](docs/media/Spoonful.mp4) · [Lift](docs/media/flatware/dip-136.png) · [Drops](docs/media/flatware/dip-198.png) · [Spill](docs/media/flatware/dip-330.png)

Press **S** for a guided scoop or **Shift-S** to pour back into the mug. Both reset the viewer to busy layout 7 with a full serving. Bounded forces and torques move the free spoon while the robot holds its starting controls. Grabbing a prop interrupts the guide. The liquid model runs during ordinary interactions too. The spoon draws from either mug when its low edge dips beneath the surface. Drops crossing a mug opening rejoin its contents. Other drops follow the spill, absorption and drying system.

The fitted paraboloid holds about 3.38 mL when level. The guided motion has to tilt the spoon to clear the mug rim, leaving about 0.24 mL on lift. The solver applies the tea’s weight at the estimated liquid centre and uses a damped response to acceleration at the bowl, including rotation around the handle. Steel submerged in the tapered mug raises the surface. Equal and opposite buoyancy loads act on both bodies. The displacement estimate samples the steel mesh against the previous liquid plane at 50 Hz. It omits drag, higher wave modes and fully coupled liquid inertia.

[Scoop at half speed](docs/media/Under-the-surface.mp4) · [Before refraction](docs/media/submerged/before-tea-90.png) · [Full tea](docs/media/submerged/after-tea-90.png) · [Diluted tea](docs/media/submerged/after-light-90.png) · [Clear water](docs/media/submerged/after-water-90.png)

A refracted ray from the mug surface tests the steel triangles in the moving spoon’s coordinates. The viewer builds a bounding volume hierarchy from the compiled visual mesh at startup. The reflected ray can also hit the handle above the liquid. Absorption varies with path length and concentration. The comparison shots change only the optical concentration at a fixed pose. The film uses the guided scoop with the original tea.

Run `.venv/bin/python submerged_check.py --movie --cameras` with Embree installed to compare 4,096 GPU rays with independent mesh intersections and render the guided dip. The camera checks turn the guided approach across the robot’s view to expose the bowl. They remove and restore the optical hierarchy at the same physical pose and compare the resulting RGB images. The robot holds its starting controls.

[Wet contact mark](docs/media/flatware/print-wet.png) · [After 12 simulated hours](docs/media/flatware/print-dry.png)

Tea clings to 15 patches under the spoon. Setting it down on the table or counter squeezes a thin film onto the surface. Even after a successful return pour, a few microlitres remain on the wood. The normal spill solver handles drying and residue. Film depth, spread, optical absorption and evaporation are estimates. The film stays pinned on the steel until contact or evaporation. It cannot run along the handle. The liquid in the bowl can still spill when the spoon accelerates or tips.

Run `.venv/bin/python immersion_check.py` to compare the steel volume with a signed mesh integral, check force and torque balance on both mugs and test slosh under prescribed acceleration. Use `.venv/bin/python scoop_check.py --close` for a guided return pour, lift and close-up of the contact mark before and after a 12-hour drying preview.

Run `.venv/bin/python scoop_check.py --movie` to record the spill or `.venv/bin/python scoop_check.py --back` to verify the return pour. Both check the volume balance at each step. Use `--robot so101` or `--robot piper` for the desktop scenes.

Run `.venv/bin/python flatware_check.py --cameras` for settling, simulated pointer lifts, close-ups and robot camera comparisons with the spoon removed and restored. These lifts apply external force through the centre of mass. The spoon and plate paths in `crumb_check.py` are prescribed.

[Table with loose tray](docs/media/tray/after-2.png) · [Stitching](docs/media/tray/after-4.png) · [Taku head camera](docs/media/tray/taku-head.png) · [Tray slide at half speed](docs/media/Tray-slide.mp4)

Press **T** and Option-drag the walnut tray. Slight and busy layouts vary its position and angle. Four feet touch the table and a rounded lip catches sliding objects. The frame and leather insert form one rigid body with an estimated mass of 776 g. The stitching and grain are shader details. Taku’s placement goal moves with the tray. A placement requires the tray to rest upright on the table and the released cube to settle for 25 control steps. The lightweight model keeps its fixed tray.

[Watch the tray catch and pour tea](docs/media/Tray-spill.mp4) · [Pour](docs/media/tray/spill-30.png) · [Collected tea](docs/media/tray/spill-72.png) · [Overflow](docs/media/tray/spill-114.png) · [Table spill](docs/media/tray/spill-150.png)

The moving liner catches falling tea and rinse water before they reach the table. A 50 × 50 grid follows the tray. The surface responds to slope and linear acceleration. Mug feet restrict flow. Tea and water move together and evaporate separately by volume fraction. Liquid weight acts at the wet footprint's center of mass. The solver estimates discharge above the 30 mm rails, combining each side into one falling stream. It approximates the tray corners and steep slopes, ignores direct collisions with the thin rail tops, and omits liquid displacement by small props, angular acceleration and horizontal slosh reaction forces.

Run `.venv/bin/python tray_flow_check.py --movie` for prescribed mug and tray motion, liquid balance, a mixed rinse test and a separate 28 N push in busy household layout 18. The movie shows the prescribed motion. The push test uses normal rigid dynamics.

[Napkin absorbing tea and lifting away](docs/media/Tray-napkin.mp4) · [Wet fabric](docs/media/tray/mop-38.png) · [Lifted](docs/media/tray/mop-96.png) · [After drying](docs/media/tray/mop-dry.png)

Use **E** for the tea setting. After spilling tea into the tray, Option-drag a napkin or towel onto the wet lining. Each cloth samples the liquid at the height of its deformed yarns. Overlapping folds and cloths share the available tea and water in each cell. Absorbed liquid increases the local fabric mass and wicks through the weave. Drying with **X** leaves tea discoloration. The uptake rate and contact tolerance are estimates. This model omits twisting the cloth to wring it out, liquid displacement by the fabric and removal of old dry stains from the liner.

Run `.venv/bin/python tray_mop_check.py --movie` to test simultaneous uptake, saturation and lifted folds on a prescribed incline. The recording uses a 15 mL spill from two staged parcels, a free napkin drop and a guided lift using the viewer grab constraint. The dry frame advances evaporation by 48 hours.

Run `.venv/bin/python tray_check.py --check` for 400 starting layouts, viewer selection and a loaded slide. Use `--movie` for a 29 N external push lasting 60 ms, `--cameras` for all three robots’ RGB observations or no flags for stills. The push test drops the cube directly into the tray, so a settled placement earns no grasp credit.

[Lemon drop at half speed](docs/media/Lemon-drop.mp4) · [Bowl close-up](docs/media/fruit/after-table-0.png) · [Peel detail](docs/media/fruit/after-loose-18.png)

The live bowl uses 120 convex sections cut from the wood scan and a flat support underneath. The lemons roll on convex hulls of the peel scans. Their initial angles vary by layout. A damped reset solve settles fruit in the bowl before the first camera observation. The wood and peel normal maps, contact shadows and highlights follow the moving bodies. Mass distribution assumes uniform density and estimated masses of 468 g for the bowl and 81 g per lemon. The fruit stays rigid.

Run `.venv/bin/python fruit_check.py --check` to check 400 initial layouts, then sample gaps between visible meshes, drift and residual speed in three settled scenes. The gap check projects peel vertices vertically onto the upward-facing bowl triangles or the support plane. Use `--movie` for a release with an initial velocity, `--cameras` for robot observations or no flags for the close-ups.

Use `env.reset(seed=3, options={"mess": "slight", "layout": 7, "cloth": True})` with `Apartment` or `VisionApartment`. Omitting the layout uses the reset seed, falling back to zero if neither is given. Run `.venv/bin/python layout_check.py --views --cameras --transfers` to check 200 starts per robot, render the three levels and run the cube, napkin and small pillow tasks in busy layout 18.

### Kitchen stools

[Both tucked in](docs/media/stools/tidy-pair.png) · [Slight clutter](docs/media/stools/slight-pair.png) · [Busy kitchen](docs/media/stools/busy-room.png) · [Seat detail](docs/media/stools/busy-seat.png)

Press **O** to see both stools, then **M** for a different arrangement. Option-drag a seat or leg to move the entire stool. Tidy places both at the table. Slight and busy vary their angles and pull one out by a seeded distance.

Each stool is a separate 3.16 kg rigid body. The live renderer uses a scooped walnut seat, wedged tenons, turned green legs and staggered rails. The physics model uses a flat cylindrical seat, capsule legs and rails, and four round foot contacts. The dimensions, mass and friction are estimates. The stock viewer shows the collision shapes. The offline Blender presentation does not include the stools.

[Slide and tip at half speed](docs/media/Stool-motion.mp4) · [Taku](docs/media/stools/taku.png) · [SO-101](docs/media/stools/so101.png) · [PiPER](docs/media/stools/piper.png)

Run `.venv/bin/python stool_check.py` to check 400 layouts, all four contacts, sliding, tipping and a simulated pointer lift. The `--movie` test applies a 20 N horizontal force through the centre of mass and a separate 49 N shove at seat height, each lasting 160 ms. It uses external forces in MuJoCo. Use `--views` for the matched scenes and `--cameras` to pull one stool out beyond the tabletop for the three robot cameras.

### Kitchen linen

[Light use](docs/media/linen/hem-7.png) · [Tea stain and folds](docs/media/linen/hem-18.png) · [Another layout](docs/media/linen/hem-37.png) · [Taku looking toward the kitchen](docs/media/linen/head.png)

Press **Y** and Option-drag the striped towel. Slight and busy layouts vary the overhang, creases, yarn color and dried mark. The solver settles a 21 × 21 cloth grid on the counter before the first observation. A closed shell gives the folded towel thickness and a stitched hem. Both the towel and table napkin shade nearby surfaces as they move. The doubled towel behaves as one sheet. The old stain stays fixed to the weave. Fresh spills darken the yarn and add a sheen where the fabric saturates.

[Watch the kitchen spill](docs/media/Kitchen-spill.mp4) · [Tea hitting fabric](docs/media/soak/frame-88.png) · [Wet towel lifted](docs/media/soak/frame-198.png) · [After release](docs/media/soak/frame-262.png)

Use `.venv/bin/python soak_check.py --movie --camera` to run the pour, check the Taku head view and regenerate the recording. External forces lift and tip the mug, followed by a simulated drag on the fabric. The test checks the liquid balance at every step and compares the wet cloth’s particle masses with the tea it holds. An inverted towel test checks the direction of flow. A separate test places both cloths in one stream and verifies that excess tea passes through a saturated patch to the next surface.

Run `.venv/bin/python towel_check.py --views` to test lifting and releasing the towel, check the hem against the counter, and compare Taku’s RGB observation with and without the towel. The camera check turns Taku’s head within its joint limits.

### Books

[Receipt pickup and release](docs/media/Receipt.mp4) · [Close up](docs/media/receipts/close-18.png) · [Another list](docs/media/receipts/close-7.png) · [Table](docs/media/receipts/wide-18.png) · [Taku head](docs/media/receipts/head-18.png)

Press **L** and Option-drag the end of the receipt. Busy layouts always put it on a book. Slight layouts sometimes leave it in the top left drawer, where it stays in tidy mode. **M** changes the position, bend, print wear and groceries. The fictional receipt uses the fridge list for that layout with sample prices in dollars. The barcode is decorative.

The 58 × 162 mm slip has an estimated mass of 0.62 g. Nine contact panels bend along eight spring hinges. Each panel experiences normal drag through still air. A curved surface follows the hinges, with a torn edge and a curled corner. Crease angles vary by layout. The paper cannot twist across its width or acquire permanent new folds.

[Earlier cup ring](docs/media/receipts/old-ring.png) · [Clean](docs/media/receipts/before.png) · [Water above and tea below](docs/media/receipts/wet.png) · [After two simulated hours](docs/media/receipts/dried.png)

Some layouts start with a faint broken cup ring or rippled paper. The layout seed fixes this wear. When an old tea ring crosses the receipt edge, the rest of the arc stays on the jacket as you lift the slip. New drops, the faucet, surface puddles and the serving tray can wet the slip. A millimetre grid carries liquid along the sheet, including around folds. Wet panels gain downward force and their hinges soften. As the paper dries, the hinges recover and fine ripples remain. Tea also leaves a brown edge. Uptake (up to about 0.43 mL), stiffness and spread are estimates. Added weight does not change inertia. Small ripples affect rendering only. The book catches excess drops and can feed liquid back into the receipt.

Run `.venv/bin/python paper_wet_check.py --render` for the matched live views and volume checks. The test directs measured drops onto the receipt, then advances evaporation with the scene held still. It also checks pickup from a tabletop and a mixed tray film.

Run `.venv/bin/python receipt_check.py` for the live views. Use `--movie` to test the Taku scene and record a scripted viewer drag. `.venv/bin/python receipt_check.py piper --check` and `.venv/bin/python receipt_check.py so101 --check` test initial clearances, viewer selection and rigid dynamics without rendering or stepping the textile and liquid solvers.

[Table stack](docs/media/bindings/after-0.png) · [Page edges](docs/media/bindings/after-1.png) · [Kitchen](docs/media/bindings/after-2.png) · [Contact test](docs/media/Book-Contact.mp4)

Press **L** for the table stack and **Shift-L** for the cookbook row. Option-drag a volume in the camera plane. Slight and busy layouts vary the alignment and pull one cookbook forward. The busy setting gives it more clearance. The ten books have individual rigid bodies with estimated masses and box contacts. They stay closed. Each page block has several inset sections with a shallow curved fore edge. The cover illustrations, cloth relief and spine lettering move with each book. Contact darkening uses the oriented collision boxes to approximate short-range occlusion.

[Clean jacket](docs/media/book-film/clean.png) · [Spilled tea and clear water](docs/media/book-film/wet.png) · [Dried jacket and receipt](docs/media/book-film/dried.png) · [Taku head](docs/media/book-film/head.png)

Both sides of the two tabletop books carry separate liquid films. Tea and water share the available space and flow downhill when a book tilts. They can transfer to the receipt, towel or napkin, drip onto another book, or fall to the table. Only tea leaves a colored mark. Each cover applies the liquid weight at the center of the wet patch. The simulation approximates a sealed jacket on a 2 mm grid. Wetting thresholds are estimates. The spine, page edges and kitchen cookbooks do not absorb spills. The collision test uses the cover pose at each liquid step, so fast swings may miss small drops.

Run `.venv/bin/python book_film_check.py --render` for the matched views. The test directs drops onto the live table, then adds tea under the receipt to isolate uptake. A separate test prescribes a 31° tilt over a second book and checks both liquid volumes, the back cover and evaporation. The head-camera comparison keeps poses fixed while switching off only the spill on the jacket.

Run `.venv/bin/python book_check.py --movie` to render close-ups, check the camera controls and ray picker, and apply a 7 N peak sideways push 96 mm above one cookbook’s centre. The test checks contact with its neighbour, resting angles, solver overlap, residual motion and reset. The robot holds position during the external push.

### Painted walls and entry

[Entry before](docs/media/plaster/before-entry.png) · [Entry after](docs/media/plaster/after-entry.png) · [Original handle](docs/media/plaster/before-handle.png) · [Turned lever](docs/media/plaster/after-handle.png) · [Panel detail](docs/media/plaster/after-panels.png) · [Baseboard wear](docs/media/plaster/after-base.png) · [Taku head](docs/media/plaster/after-head.png)

The live renderer adds plaster grain, brush marks on painted wood, dust on horizontal ledges and layout-dependent scuffs near the floor. The eleven wall panels and three door panels use mitered molding with a curved cross section. The brass grip, spindle, screws and key plate are separate surfaces. The keyhole and screw slots are shaded details. The lever and the bolt each have their own return spring.

[Watch the latch and door](docs/media/Entry.mp4) · [Pressed grip](docs/media/entry/motion-30.png) · [Open door](docs/media/entry/motion-104.png) · [Landing](docs/media/entry/landing.png) · [Evening, shut](docs/media/entry/evening-shut.png) · [Evening, open](docs/media/entry/evening-open.png)

Press **Q** and Option-drag the brass grip down by about 100 pixels. Keep holding it down and drag left to pull the door toward you. Release it once the door clears the frame. Option-drag the door right to close it. **Shift-Q** gives a close-up for inspecting the latch. A horizontal drag applies torque for as long as you hold it. The door can coast after release.

The 26 kg leaf swings inward up to 87°. The two grips share a spindle. A spring tendon pulls the bolt when the handle turns and allows the strike ramp to push it back independently on closing. The strike and bolt have a dedicated contact mask. The landing has a tiled floor, a low threshold, a framed print and an opal ceiling light. The live renderer casts soft shadows through the opening from the globe. Six regions of the print wall return diffuse light through the doorway. The wall brightness comes from a fixed model of the empty landing. The door and moving objects block the paths into the apartment each frame. The closed door skips these seven shadow views. The baked apartment light field has not been recomputed. Masses, friction, spring rates and light output are estimates.

Run `.venv/bin/python entry_check.py --movie` to record a scripted Option-drag in the Taku apartment. The test pulls on the closed door, presses the grip, swings the leaf open, closes it and checks that the bolt holds again. Use `--robot piper` or `--robot so101` without the movie to exercise the same interaction in the desktop scenes. The robot stays in place. Run `.venv/bin/python landing_check.py` for the doorway clearance, block trajectory and evening light comparison.

[Door closed](docs/media/landing-light/closed.png) · [Partly open](docs/media/landing-light/ajar.png) · [Open](docs/media/landing-light/open.png) · [Stool in the doorway](docs/media/landing-light/stool.png)

Run `.venv/bin/python landing_light_check.py` to stage the stool and measure direct and reflected light on the floor before, during and after the obstruction. The test prescribes the door angle and stool pose.

Run `.venv/bin/python plaster_check.py --render` for the current views and geometry checks. The saved before views are historical. Use `--robot piper` or `--robot so101` without rendering for contacts in the other apartments. The test checks mesh winding and uses MuJoCo distance queries with the maple block at each of the 56 molding rails and the lever and spindle. Contact approximations use boxes for the rails and capsules for the hardware. The 41.5 mm gap is measured to the door slab, with less clearance where the raised molding passes behind the grip.

### Kitchen walls and lighting

[Stove and sink comparison](docs/media/Backsplash.png) · [Counter lighting in daylight and at dusk](docs/media/Kitchen-Lights.png) · [Cooking spatters](docs/media/tile/after-dusk-7.png)

The 108 glazed tiles use balanced end cuts, narrow recessed grout lines, metal edges and a sealed bottom joint. Mineral spots near the faucet and oil spatters near the stove vary with the mess layout. Tidy mode removes those marks. One flat collision slab spans the small surface irregularities and joints.

[Moving view along the glaze](docs/media/Window-on-glaze.mp4) · [Curtains open](docs/media/glaze/open.png) · [Curtains closed](docs/media/glaze/closed.png) · [Mug moved](docs/media/glaze/moved.png) · [Taku head](docs/media/glaze/head.png)

When the backsplash enters the view, the live renderer and RGB cameras capture one additional 2000 × 270 image from behind the tile plane. It stores linear color and the distance of the first hit from the wall. The glaze distorts the reflection locally, blurring distant features more than nearby objects. Grout stays matte. The tiles share one plane, with a local room probe at strongly curved edges. Reflections stop after one bounce.

Run `.venv/bin/python glaze_check.py --movie` to check projection, curtain occlusion and the depth of a reflected mug. The test sets the mug and curtain positions directly. The four-second clip moves the camera across a stationary kitchen with open curtains.

[Vases before](docs/media/vases/before-pair.png) · [After](docs/media/vases/after-pair.png) · [Glaze](docs/media/vases/after-detail.png) · [Taku](docs/media/vases/after-head.png) · [Wooden spoon](docs/media/vases/after-holder.png) · [Drop at half speed](docs/media/Vase-drop.mp4)

Press **Shift-A** to look at the vases. In slight layouts the maple spoon sometimes stands in the small vase with its handle down. Try `.venv/bin/python realtime.py --household --mess slight --layout 1` and Option-drag the spoon up. Busy layouts still put the spoon in the open crock.

The live renderer and camera use the vase scan's surface normals and roughness maps with a smoothed silhouette. Each rigid vessel has 26 sectors and eight vertical sections around an open neck, a continuous disk at the centre of the floor and ten contact points around its foot. The mass distribution comes from the scan with estimated total masses of 1.26 and 0.53 kg. The vases support solid objects. They do not retain liquid or break.

Run `.venv/bin/python vase_check.py --check` for inside and outside collision probes, spoon selection and 200 slight layout seeds. Use `--drop --movie` to stage a free spoon above the smaller vase and record the fall. Omit both flags for the matched daylight views.

[Stocked kitchen](docs/media/cupboard/wide.png) · [Pantry](docs/media/cupboard/pantry.png) · [Tea tins](docs/media/cupboard/tea.png) · [Dishes](docs/media/cupboard/dishes.png) · [Taku looking up](docs/media/cupboard/head.png)

Press **N** to face the dishes or **Shift-N** for the pantry. Option-drag a door down to swing it open. Option-drag a tin, mug or plate to move it. **M** varies setbacks, handle directions, label angles and the alignment of the plate stacks in slight and busy layouts. Tidy returns them to a fixed arrangement.

The stored mugs and plates use the open ceramic collision shapes from the counter. They stay dry and have no liquid fields. The viewer uses cylindrical picking proxies and approximate contact shadows for upright items. Run `.venv/bin/python cupboard_check.py` to capture staged open doors and the Taku camera. Use `--physics` to check 96 layouts and cycle all four doors or `--pick` to test viewer selection, lift and release.

[Lifting a tea tin lid at half speed](docs/media/Tea-tin.mp4) · [Counter](docs/media/cupboard/open.png) · [Inner seal](docs/media/cupboard/seal.png) · [Lid after release](docs/media/cupboard/landed.png)

**A** looks at the counter beside the vases. Slight and busy layouts can leave a drink tin there with its cap nearby. Try `.venv/bin/python realtime.py --household --mess busy --layout 7` for Sencha. Tidy returns the 11 tins to the cupboards with their caps on. Hold **Shift-Option** and drag a cap up to clear the rim, then sideways to move it away. Ordinary Option-drag follows the camera plane.

Each 31 g cap has a disk and a ring of 16 convex pieces around the narrower neck. Gravity and friction hold it in place. The foil seal and folded tab are fixed. The contents contribute estimated mass and have no separate motion. Run `.venv/bin/python tin_check.py --reseat` to drop all caps 26 mm onto their tins with small offsets. Use `--movie` to stage the cap on the counter tin, select it through the viewer and record the simulated lift, carry and release.

[Original upper cabinets](docs/media/uppers/before-wide.png) · [Walnut frames](docs/media/uppers/after-wide.png) · [Door open](docs/media/uppers/after-open.png) · [Taku](docs/media/uppers/after-head.png)

The four upper doors have 7 mm recessed fields. Each frame uses separate cuts of the walnut scan with the grain running along each rail and stile. **M** changes oily thumb marks beside the pulls. Tidy removes them. Run `.venv/bin/python upper_check.py` to check panel depths and capture the live views with a staged door angle and robot pose.

[Kitchen overview](docs/media/joinery/lived-0.png) · [Brass grip](docs/media/joinery/lived-2.png) · [Open drawer](docs/media/joinery/lived-4.png) · [Taku head camera](docs/media/joinery/head.png)

Small chips, paint texture and worn brass stay fixed across resets. **M** varies dried runs and fingertip smudges on the painted fronts. **Shift-M** cycles the mess level and tidy clears both kinds of residue. These are simulated traces of prior use in the live and robot camera shaders. They move with the drawer and do not accumulate during manipulation.

The 22 articulated drawers have recessed panels and 7 mm raised frames. They share turned brass pulls with four upper doors. The live viewer and robot cameras use a filtered diamond pattern on the grip. MuJoCo approximates the grips, stems and mounting collars with cylinders and the recessed front with five boxes. The grooves affect shading only. The static panels beneath the sink stay flat. Mouse selection still uses the original simplified meshes. Run `.venv/bin/python joinery_check.py lived --physics --head` to check the grips, move all mechanisms with a book in a drawer, and capture the kitchen views.

[Kitchen](docs/media/switch/day.png) · [Rocker on](docs/media/switch/on.png) · [Locator with lights off](docs/media/switch/off.png) · [Taku head on](docs/media/switch/head-on.png) · [Taku head off](docs/media/switch/head-off.png)

Press **Shift-U** for a close view and Option-click the rocker, or press **U** from anywhere. The rocker controls both strips. A firm contact against the upper half turns them on, and the lower half turns them off. Its amber locator appears when the strips are off. The three duplex outlets have recessed slots and modelled buttons. They are decorative. A fixed box approximates each cover, and a separate fixed contact box senses the rocker. The rocker angle is visual. The estimated switching threshold is 0.027 N·m around the pivot, sampled once per simulation tick.

The viewer preserves light settings when shuffling. A fresh Python reset defaults to on unless you pass `options={"task_lights": False}`. Set `env.cam.task_lights` on a `VisionApartment` to switch the lights between observations. Run `.venv/bin/python wall_switch_check.py` for a supported block press, pointer selection, matching exposures, resets and a Taku camera comparison.

Each strip samples eight positions along its diffuser. Local depth maps test occlusion for the visible scene and for the moving surfaces that supply indirect lighting. The strips use an approximate glossy reflection. The depth passes cover nearby rigid objects and omit deforming fabric and very oblique rays. The room reflection probes are baked with the strips off.

Run `.venv/bin/python tile_check.py` to check spacing, impact against the wall, RGB and reflected-power changes, and shadow response when a cookbook moves. The diagnostic moves a book directly to isolate the shadows. It uses a separate MuJoCo slide for the wall impact.

### Appliances

[Kitchen comparison](docs/media/Appliances.png) · [Refrigerator motion](docs/media/Refrigerator.mp4) · [Shelf detail](docs/media/Cans.png) · [Ceramic jars](docs/media/Canisters.png) · [Glass cooktop](docs/media/Cooktop.png)

[Clean steel](docs/media/refrigerator/after-clean.png) · [Finger marks](docs/media/refrigerator/after-grip.png) · [Kitchen view](docs/media/refrigerator/after-room.png) · [Taku head](docs/media/refrigerator/after-head.png)

Press **F** to inspect the refrigerator. The brushing runs along the pulls and across the doors. The layout sets the height and strength of oily marks around each grip. They move with the steel and clear in tidy mode. Slide the towel or napkin against the steel to remove grease. A damp cloth works faster. Holding a cloth against the door without sliding leaves the marks intact. Run `.venv/bin/python refrigerator_check.py` to isolate the marks in a fixed view, check pixel replay and capture a staged head view.

[Shopping list](docs/media/refrigerator/note-18.png) · [Another layout](docs/media/refrigerator/note-7.png) · [Door open](docs/media/refrigerator/note-swing.png) · [Taku looking up](docs/media/refrigerator/note-head.png)

Press **F** and shuffle with **M**. The right door carries a torn, curled sheet and an enamel magnet. The layout sets the shopping items, crossed-off lines, position, angle and curl. Tidy clears the door. The magnet holds the top edge against the door. The sheet casts shadows and flexes with the door. Neither piece has independent grasp behavior. The lettering uses Bradley Hand on macOS and falls back to Pillow's default font elsewhere.

Run `.venv/bin/python shopping_list_check.py` to check bounds for 128 layouts, compare the mesh against the hinge transform, render a staged Taku head view and verify removal, variation and replay in a single live renderer.

[Door closing at half speed](docs/media/Shopping-list.mp4) · [Peak deflection](docs/media/refrigerator/flex-0.png) · [Settled](docs/media/refrigerator/flex-35.png)

Use **Shift-F** to open and close the refrigerator. Three connected strips bend and twist below a fixed band under the magnet. Hinge acceleration, gravity and estimated air drag drive the motion. The solver takes five implicit steps per simulation tick and limits travel into the steel. It assumes 85 g/m² paper with estimated stiffness and damping. It omits direct hand contact, forces back onto the door and permanent deformation.

Run `.venv/bin/python paper_flex_check.py --movie` to record the hinge motion in busy layout 18, check four sheet placements against the same motion and replay the closing section with a camera attached to the door. The test measures both grid directions, magnet attachment, panel clearance and recovery. Add `--replay` to reuse the saved hinge trace.

[Before wiping](docs/media/refrigerator/oily.png) · [After wiping the door](docs/media/refrigerator/panel.png) · [After wiping the handle](docs/media/refrigerator/handle.png)

Run `.venv/bin/python steel_wipe_check.py` for a free towel slide under gravity, prescribed strokes on both doors, the freezer drawer and their pulls, and matched renders of the right door. The solver samples relative motion at 50 Hz on the linen moisture grid. It stores residual oil on a 3.2 mm panel grid and three separate cylindrical handle maps. The removal rates are estimates. The model approximates the rounded rectangular grips as cylinders and omits oil transfer back to the cloth, new prints and pressure-dependent cleaning.

[Cooktop reflection](docs/media/hob/after-1.png) · [Taku head camera](docs/media/hob/head.png) · [Wet ring](docs/media/hob/ring.png) · [Dry trace](docs/media/hob/dry.png) · [Runoff](docs/media/hob/spill.png)

Press **Shift-Y** to inspect the cooktop. Slight and busy layouts vary the oil spatter, pan residue and smudges near the controls. A reflected camera under the glass captures the room above the surface, including moving props outside the main view. The reflection uses a 960 × 512 image and omits recursive reflections. Wet marks distort that image. The heat zones remain off. Residue from past cooking is decorative.

Run `.venv/bin/python hob_check.py` to drop a mug onto the glass in the detailed Taku scene, check its contact and friction, move it and inspect the reflection and drying ring. The test stages the head camera and introduces a 14 mL parcel near the front lip to check flow onto the stone below. Wet friction is an estimate. The thin film uses circular patches and cannot model liquid backing up against the glass from the surrounding counter.

Use **F** for the refrigerator view. Option-drag an individual door or drawer or press **Shift-F** for a full cycle one direction at a time. This uses bounded joint forces, with the same controller as the other cabinets. The refrigerator light follows the hinge angles. The freezer slides on one joint. In slight and busy layouts, the door bins carry one and two loose cans respectively. The cooktop zones and touch markings are visual only. The stove has no heating model.

The live viewer places the paper lamp half a metre farther toward the window wall to clear the doors. The Blender presentation retains its original layout. The simulation uses simplified contacts and estimated masses. The can tabs are attached. The eight jar lids are independent rigid bodies. There is no refrigeration or thermal model.

[Busy counter](docs/media/pantry/counter-18.png) · [Slight clutter](docs/media/pantry/counter-7.png) · [Shelf](docs/media/pantry/shelf-18.png) · [Taku looking toward the kitchen](docs/media/pantry/taku-head.png) · [Spoon and lid motion](docs/media/Pantry.mp4)

Use `.venv/bin/python realtime.py --mess busy --layout 18` and press **Y**. Option-drag the spoon up to remove it. The loose cedar lid sits near the front of the counter. **M** changes which pot is in use and the clusters on the shelf. Slight layouts leave the spoon flat and sometimes bring down a closed jar. Tidy leaves all eight jars closed on the shelf.

Sixteen convex sections and a solid base form each open jar. A shallow circular plug on each lid fits inside the rim. The spoon uses a capsule and two ellipsoids for contact. Its carved bowl is visual and the pots contain no simulated ingredients. The motion clip uses external forces and torque. Run `.venv/bin/python pantry_check.py` for 400 initial placements, picking, spoon contact and lid lift tests. Use `--movie`, `--views` or `--cameras` separately to regenerate the examples. The extra free bodies change the detailed physics state. Recreate earlier layouts from their seeds instead of loading older position or velocity arrays. Camera and actuator dimensions are unchanged.

Run `.venv/bin/python appliance_check.py --movie` to capture the opening and closing sequence and test the shelf heights, bin contents and travel limits. Use `--robot so101` or `--robot piper` for the alternate scenes. The keyboard sequence applies external forces to the mechanisms. The robot does not operate the doors.

### Dinnerware

[Table mug](docs/media/ware/after-cup.png) · [Stacked plates](docs/media/ware/after-plate1.png) · [Dipped glaze](docs/media/ware/after-counter_cup.png) · [After a meal](docs/media/ware/after-plate3.png)

The live viewer and robot cameras use turned meshes for both mugs and all five plates. The solver’s tapered liquid volume sets the mug interior. The visible feet and centres of the plates match the stack spacing. Painted lines, firing marks and scratches move with each piece. Busy layouts add dried sauce to two dishes. The renderer approximates contact shadows using the moving feet and rims.

[Watch a wet ring dry](docs/media/Water-rings.mp4) · [Fresh on walnut](docs/media/rings/wood-wet.png) · [Dry on walnut](docs/media/rings/wood-dry.png) · [Counter](docs/media/rings/stone-wet.png) · [Sliding contact](docs/media/rings/slide.png)

Slight and busy layouts give both mug bases a small, seeded amount of rinse water. Tidy starts with dry bases. Lift a mug with Shift-Option-drag and press X to advance drying. Each mug carries 64 wet patches around its base. Their initial volumes vary smoothly around the rim and rotate with the mug. Lower spots on a tilted foot transfer more water. Thin patches evaporate first. The surface stores the deposited water independently, so turning or lifting the mug leaves the existing mark in place. The local friction samples both films. Older marks can have a faint offset arc and drying droplets. Those arcs are seeded visual details. Short sliding paths spread that water over a larger area. The footprint shader varies the rim with local texture and exposes mineral residue as the film evaporates. The original layout marks also respond to wiping.

[Old ring](docs/media/rings/original/wood-dry.png) · [Updated residue](docs/media/rings/wood-dry.png) · [Uneven drying](docs/media/rings/wood-receding.png) · [Taku](docs/media/rings/taku.png) · [SO-101](docs/media/rings/so101.png) · [PiPER](docs/media/rings/piper.png)

Run `.venv/bin/python footprint_check.py --movie --cameras` to check rotation, tilt and evaporation, apply an upward force to the mugs, record the table and measure the visible difference on each robot. The rotation and tilt checks prescribe orientations directly. The lift and slide tests use forces in MuJoCo. Drying speeds up to 20 simulated seconds per frame after the lift. The starting moisture, transfer rate and evaporation are estimates. The model tracks rinse water separately from tea and retains up to 48 contact segments. The thin film and larger tea spills have separate liquid budgets. Both contribute to sliding friction.

[Compare the same push on dry and damp walnut](docs/media/Traction.mp4) · [Final positions](docs/media/traction/comparison.png)

In the detailed apartment, the two mugs and five plates use local sliding friction where their ceramic feet meet the table or counter. Eighteen samples across each curved foot section estimate the film under it from rinse water, wiped sectors and spilled tea. During motion the model updates friction and tracks contact every four physics steps. Dry residue adds no lubrication. Mug handles, fingers, plate stacks and the rest of the room retain their original contact properties.

Run `.venv/bin/python traction_check.py --movie` for matched pushes in busy layout 18. The movie shows the table mug in quarter-speed playback with holds at the ends. Each trial applies a horizontal force at each mug’s centre of mass for 240 ms, after the same settling interval. The dry trial advances evaporation by an hour before pushing. Use `--robot so101` or `--robot piper` for the other setups. The script also checks partial wiping and a small spill under a plate. The dry coefficients are 0.47 for mugs and 0.44 for plates. The estimated wet limits are 0.32 on walnut and 0.275 on stone with a 43 µm thickness scale. These are uncalibrated simulation parameters. The model omits suction, hydrodynamic lift and separate static and kinetic coefficients.

### Creases from handling

[Watch both fabrics fold](docs/media/Linen-folds.mp4) · [Napkin before](docs/media/creases/napkin-24.png) · [Released](docs/media/creases/napkin-214.png) · [Towel before](docs/media/creases/towel-24.png) · [Released](docs/media/creases/towel-214.png)

Press **G** and Option-drag the napkin edge back over itself. Hold the fold for a second before releasing. In the kitchen, use **Y** and gather the towel across its width. The mesh remembers sharp bends separately along the two yarn directions. Local water load speeds up crease formation. Reversing a fold can flatten it, and resetting the room restores the original pressed folds.

Run `.venv/bin/python linen_crease_check.py --movie` for two guided pulls at normal speed. The test freezes rigid supports and moves a single cloth vertex using the viewer grab constraint. It repeats each pull with crease memory disabled for the [napkin](docs/media/creases/napkin-elastic.png) and [towel](docs/media/creases/towel-elastic.png), then compares dry and damp responses to an identical prescribed bend and checks that pressing the fold flat reduces the crease. The thresholds and rates are estimates. Only sustained changes during a grab set a new crease.

[Damp towel](docs/media/creases/towel-damp.png) · [Dry with fixed creases](docs/media/creases/towel-unrelaxed.png) · [Dry after recovery](docs/media/creases/towel-relaxed.png) · [Damp napkin](docs/media/creases/napkin-damp.png) · [Recovered napkin](docs/media/creases/napkin-relaxed.png)

After release, 32% of each change in resting bend persists. The rest decays with an estimated time constant of six hours dry and one hour at full saturation. Each yarn uses the moisture history of nearby cells. Grabbed cloth holds its set. Recovery pauses during a grab. These values are illustrative and do not account for material ageing or pressure from objects left on top.

Press **Shift-X** twice to preview a day of drying. The mesh settles toward the recovered shape when motion resumes. Run `.venv/bin/python linen_recovery_check.py --views` to compare a day in one jump with 1,440 one-minute steps. The stills use a controlled tea trail and one second of settling with rigid supports fixed. Both dry comparisons start from the same released mesh with the same mass.

### Wiping the table

[Watch the napkin wipe](docs/media/Wipe.mp4) · [Before](docs/media/wipe/napkin-48.png) · [Contact](docs/media/wipe/napkin-110.png) · [After](docs/media/wipe/napkin-180.png) · [Head camera before](docs/media/wipe/head-48.png) · [Head camera after](docs/media/wipe/head-180.png)

Press G to bring out the napkin. Option-drag its near edge across a mark, keeping it low against the table. The kitchen towel can also wipe the counter. The simulation samples the folded cloth every 20 ms. Yarns in contact absorb water up to their remaining capacity. A separate rinse-water field moves with the liquid in the weave, contributes to the textile mass and dries without leaving a tea stain. Motion fades mineral deposits faster when the wiping cloth is damp.

Run `.venv/bin/python wipe_check.py --movie` to repeat the tests. The recording uses an external force to lift the mug and pulls one napkin vertex through the same cloth solver used by the viewer. The partial-contact tests prescribe fabric geometry for each textile. Water rings use 64 angular samples per contact segment. The older layout marks use four local coverage maps. Uptake and scrubbing rates are illustrative. Dried tea pigment, wear in the wood and scratches persist.

[Previous stack](docs/media/ware/original-stack.png) · [Updated stack](docs/media/ware/contact-stack.png) · [On the table](docs/media/ware/contact-rest.png) · [Tilted](docs/media/ware/contact-tilt.png)

The renderer estimates how much indirect light reaches the wood, stone and nearby ceramics using the height and width of the foot, skirt and lip. These circular contours move with the dishes. The underside also darkens near the table, counter or a lower plate. Direct sun uses its own shadow map. The approximation assumes locally parallel surfaces and is less accurate at steep angles.

Run `.venv/bin/python ware_shadow_check.py` to render the stack and four controlled plate poses. The test checks that the same patch of wood brightens as the plate rises by 25 and 105 mm.

[Earlier mug](docs/media/ware/glaze-before-cup.png) · [Glazed mug](docs/media/ware/glaze-cup.png) · [Kitchen mug](docs/media/ware/glaze-counter_cup.png) · [Plate glaze](docs/media/ware/glaze-plate1.png)

Glaze, stains and exposed clay have different highlight widths. The two mug sizes and cupboard mugs use baked local shadows at the handle joints and inside the lip. The field covers a 38 mm radius and travels with the mug. It estimates diffuse occlusion in the dry ceramic and does not account for changes in the fill level. Direct sunlight uses live shadow maps.

Run `.venv/bin/python ware_check.py glaze` to verify triangle orientation, support spacing, body transforms, joint occlusion and liquid taper, then render the four views. After editing a mug mesh, rebuild `assets/live/mug_shadow.npz` with `.venv/bin/python tableware.py` using the same Embree installation as the robot finish bake. The bake traces four sets of 64 cosine-weighted rays per vertex.

[Cube landing inside the mug, 8× slow motion](docs/media/contact/MugDrop.mp4) · [At rest](docs/media/contact/drop-79.png)

[Maple block floating in tea at half speed](docs/media/Floating-maple.mp4) · [Entry wave](docs/media/floating/tea-6.png) · [Immersed](docs/media/floating/tea-8.png) · [Clear water comparison](docs/media/floating/water-8.png) · [Surfacing](docs/media/floating/tea-13.png) · [Settled](docs/media/floating/tea-60.png)

In exploration mode, use Option-drag to lift the block over a filled mug and release it. The 65 g block floats in a deep serving and can bottom out in a shallow one. The simulation clips columns of the rounded block to the tapered mug and solves jointly for displaced volume and liquid level. It subtracts the submerged solid when estimating the liquid mass distribution. Buoyancy and drag act at the submerged centroid and the mug receives an equal and opposite load. Near a mug, forces update at 4 ms intervals. The free surface and overflow update every 20 ms.

The block darkens where it gets wet. The viewer and robot cameras use the same local moisture history, refracted wood grain and surface ripples. The wet sheen fades and a faint tea tint remains. The finish is visual and adds no liquid mass. Drag and damping are estimates. A rapid entry displacing more than 12 mL in 20 ms can raise an uneven crest around the block in an upright mug. The mesh balances the crest against the surrounding trough by projected triangle area. The wave damps out over half a second. Scattered bubble clusters pop over the next few seconds. Both effects are visual approximations. The underlying tilted plane still governs buoyancy and overflow. The wave cannot throw detached droplets or exert a separate force on the block.

Run `.venv/bin/python float_check.py` for volume, reaction force, drying and reset checks followed by a drop into the kitchen mug. Use `--movie` for the table mug at 65% of a standard serving. The video records every simulation step at 25 fps. The clear comparison changes the optical concentration only. Add `--cameras` to change the submerged cube’s dye temporarily in each robot view and check exact replay. The test sets the starting pose above the mug and releases the cube under gravity.

The detailed MuJoCo model uses 16 wall sections and 11 sections along each mug handle. Each plate has a flat well, a ring foot and 24 curved rim sections. The textile solver uses the same convex hulls. The contact surfaces approximate the smooth glaze, especially at the joins. The previous 397 g mug mass is an estimate for the dry ceramic. The tidy kitchen places the filled mug beside the plates because it can rock and drift on the simulated five-plate stack.

As tea shifts in either mug, the simulation updates the collision bounds in the new inertial frame. This keeps the six foot sections in contact with the support. Run `.venv/bin/python mug_bounds_check.py` to compare normal collision detection against exhaustive pairs at five fills and eight orientations per mug. The check also verifies that emptying each mug restores its dry bounds.

Run `.venv/bin/python ceramic_check.py --views` to test both openings, lift the mugs with a 12 mm pin in an isolated gravity fixture, check the plate rim at 96 angles and record a 50 mm cube falling into the emptied table mug in the apartment. The pin is a test fixture. The robot demos still use their own grippers.

### Pouring tea

[Original surface](docs/media/infusion/before-0.png) · [Table mug](docs/media/infusion/after-0.png) · [54% serving](docs/media/infusion/after-1.png) · [Kitchen mug](docs/media/infusion/after-2.png)

The live renderer curves the tea up against the glaze. The center lowers to compensate for the raised edge. The profile fades as the surface reaches the bottom or lip. Reflected rays can meet the ceramic wall, and the color varies with the length of the refracted path through the tea. Small bubble clusters follow the mug and fade with simulated time. Their lifetimes and the absorption coefficients are visual estimates. The fluid solver still uses a plane for volume, load and spill calculations.

[Full tea](docs/media/infusion/clear-0.png) · [Clear water](docs/media/infusion/clear-water.png) · [Half serving](docs/media/infusion/clear-1.png) · [Taku head camera](docs/media/infusion/taku-tea.png)

The eye ray refracts at the curved surface and intersects the closest part of the teaspoon, rounded maple cube, tapered inner wall or floor of the mug. The return path toward the sun uses the moving fluid plane and tests visibility through the window. The spoon can reflect the inner glaze or the room through the liquid surface. The calculation allows one internal reflection, skips focused caustics and tests only the teaspoon and cube among loose objects. The camera comparison switches the optical concentration at fixed volume and pose, then verifies that restoring the original fill reproduces the RGB observations.

Run `.venv/bin/python infusion_check.py clear --cameras` to compare all three robots, test 4,096 GPU ray lengths against a numerical reference, check both mugs at four serving sizes and eight tilts and refresh the live close-ups. The check integrates the displaced volume on surfaces surrounded by the mug wall and checks for finite coordinates during pouring.

[Watch the live pour](docs/media/Pour.mp4) · [Mid-pour](docs/media/Pour-68.png) · [Afterward](docs/media/Pour-172.png)

Press **T** or **Y** for a clear view. Hold Shift and Option as you start dragging a cup. Move up about 140 pixels, then left or right by about 110 pixels. Hold the tilt to pour more. Drag back to upright before lowering the cup and letting go. **R** resets the cups and clears spills. The preview uses the same drag forces and torques with a scripted pointer.

Run `.venv/bin/python realtime.py --mess busy --layout 18 --serving 0.5` for a half serving in both mugs. Use a fraction from 0 (empty) to 1 (the default serving with room below the rim). The same option works in `env.reset(options={"serving": 0.5})`. A standard serving adds 355 g at the table and 311 g in the kitchen.

[Standard serving](docs/media/payload/serving-100.png) · [Half serving](docs/media/payload/serving-50.png) · [Empty](docs/media/payload/serving-0.png) · [Tidy kitchen](docs/media/payload/kitchen.png)

The detailed environment uses water density and integrates the submerged part of the tapered interior to update the mass, center of mass and inertia in MuJoCo at 50 Hz. The tea moves with the ceramic between updates. This approximation omits fluid momentum exchange and recoil from the outgoing stream. Run `.venv/bin/python mug_check.py --views` to check free fall, support force, handle torque, reset and stability on the counter and render the comparison.

The live renderer and robot RGB cameras share a free surface for each cup. A damped response to acceleration tilts the surface. A volume integral through the tapered cup locates the fill line and the hydraulic head over the lip determines outflow. Released parcels follow gravity to the worktop, counter, floor or sink. Off-center pours spread across the steel first. Tea and runoff leave the simulation when they reach the strainer. A direct faucet jet forms a shallow layer over the slots before draining. The renderer blends wet areas on each surface and adds impact ripples. Run `.venv/bin/python tea_check.py --movie` to check the volume balance, both pours, reset, floor and sink routing, and rebuild the video.

[Watch tea run off the table](docs/media/Runoff.mp4) · [Taku head camera](docs/media/runoff/head.png) · [Edge close-up](docs/media/runoff/spill-116.png) · [Floor](docs/media/runoff/spill-168.png)

For a spill over the edge, move the mug centre about 20 cm in from the left edge of the table. Lift and tilt it toward that edge. The wet front can reach all four table edges and the front lip of the kitchen counter. Each exposed length feeds narrow streams that accelerate under gravity and separate into drops. The rendered stream transmits more background light where it thins. Hard impacts can send a small fraction of the landing volume back into the air as spray. **R** clears the remaining streaks and puddles.

Run `.venv/bin/python runoff_check.py --movie` for the six-second demonstration. It also tests corner flow, all four table edges, the kitchen counter, contained spills, volume conservation, reset and Taku’s head image. Use `--views` for stills and the camera comparison without encoding a movie.

The runoff model uses spreading circular footprints, a nominal 2.8 mm film and a weir approximation. These parameters and the breakup and splash thresholds are illustrative. Marks on the vertical faces are visual. Rigid objects do not divert the water and the model omits overflow across the raised sink trim. Refraction uses the visible background in the current view. The stock MuJoCo and offline Blender views retain the original fixed liquid meshes.

### Drying and tea residue

[Fresh spill](docs/media/drying/counter-0.png) · [After 12 hours](docs/media/drying/counter-12.png) · [Dry counter](docs/media/drying/counter-24.png) · [Dry walnut](docs/media/drying/wood-24.png) · [Head camera](docs/media/drying/head.png)

Let a spill settle, then press **X** for an hour or **Shift-X** for twelve. Use **Space** to pause first for a matched view. The shortcut applies evaporation to existing pools, edge streaks and absorbed tea, and updates the resting bends of released fabric. It leaves cups, airborne droplets, cloth motion, wicking and the robot clock alone. The title shows the accumulated preview time. **R** restores the original layout and clears new stains. In Python, call `env.tea.dry(seconds)` on a detailed apartment.

During ordinary simulation, drying runs each tick. The rate is an illustrative 0.24 mm of water per hour of exposed area. Wetted areas recede more slowly than their volume. The renderer retains up to 48 spill footprints with darker residue at their edges. Moisture loss reduces the mass of each cloth particle. Dry fibres retain a tint from peak tea uptake. The shader estimates a broken tide line where uptake changes sharply across the weave. Clear water alone leaves no tea pigment. This approximation ignores ambient humidity, temperature, evaporation from the cups and shielding by objects.

Run `.venv/bin/python drying_check.py --views` to reproduce the comparison. The test emits measured portions of tea over both surfaces, checks the liquid and vapor totals, and compares Taku’s head view with surface residue enabled and hidden.

### Wet napkin

Press **Shift-G** to start a spill and transfer. An external scripted force tips the cup before the arm moves. The robot then uses its usual napkin grasp. Switch robots with **Tab** to run the same sequence again. For a manual spill, use **G** and Shift-Option-drag a mug over the cloth.

[Pour and lift](docs/media/Wet-Napkin.png) · [Three grippers and wrist cameras](docs/media/Wet-Grasps.png) · [Taku video](docs/media/Wicking-taku.mp4) · [SO-101 video](docs/media/Wicking-so101.mp4) · [PiPER video](docs/media/Wicking-piper.mp4)

The kitchen towel and napkin each carry a 64 × 64 moisture grid. Falling tea meets the nearest cloth first, up to the first solid support surface. Contact with a wet surface draws down the puddle. Moisture spreads along the two yarn directions, and the peak saturation leaves a mark. Absorbed water adds mass to nearby simulation particles, changes the stretch constraint corrections and contributes to the gripper load. Saturation capacity, spread rates and stain colour are estimates. Water in the dish towel also moves downhill along hanging folds. The estimated capacity is 1.8 g of water per gram of dry fabric. Opposing gripper tips can squeeze out liquid when the compressed yarns exceed their reduced capacity.

The pinch model uses the same jaw distances and normal force as the grasp solver. At each 20 ms step, saturated yarns give up some of their excess liquid. The lowest contributing yarn releases a drop carrying the local tea and water mixture and the yarn velocity. The source patch is excluded within 10 mm in cloth coordinates to avoid immediate reabsorption. Other folds can catch drops. Compression, capillary retention and the maximum release of 25 µL per step are estimates. The model covers a local pinch. It does not simulate twisting or fluid pressure within the weave.

[Taku pinch and underside at half speed](docs/media/Squeeze-taku.mp4) · [Unadjusted underside](docs/media/squeeze/taku-9.png)

The left camera shows the gripper. The right camera looks up from just above the table with lifted shadows to make the drops visible. This exposure adjustment is confined to the diagnostic movie.

Run `.venv/bin/python squeeze_check.py taku --movie` with `taku`, `piper` or `so101`. The test stages about 2.23 mL of mixed tea and water at the grip during an actuator-driven lift. It checks liquid balance, local capacity and changes in fabric mass. The Taku test also prescribes open and closed tip positions on flat napkin and towel samples above the table. The normal Shift-G spill can leave the grasp area dry enough that no drops form.

Run `.venv/bin/python wet_check.py --views` for the material tests, per-tick volume balance and three transfer checks in slight layout 7. The videos cut from the end of the spill to the approach. In the camera comparison the two rows show inspection and wrist views. Columns show Taku, SO-101 and PiPER.

[Watch the GPU capture](docs/media/Realtime.mp4) or compare [stock MuJoCo](docs/media/before.png), [live lighting](docs/media/gpu0.png) and [Cycles](docs/media/v4-0384.png) at control tick 384. The three views use the same camera pose. The recording is encoded at 25 fps using every second tick of the 50 Hz simulation.

The default viewer reads mesh data and live transforms directly from MuJoCo. Its OpenGL 4.1 passes include three fixture and sky shadow maps, two solar shadow maps, two lamp shadow atlases, cloth shading, an HDR exterior, screen-space ambient occlusion, reflections, glow and lens blur. Reflection details can fade at frame edges. The east and south walls and the fixed entry door now enclose the live apartment. Moving the orbit camera outside either wall hides that side for inspection. The wall collisions stay active. The older offline blend retains the original cutaway.

[Watch a cloud pass over the table](docs/media/Passing-cloud.mp4) · [Clear](docs/media/clouds/room-0.png) · [Partly cloudy](docs/media/clouds/room-1.png) · [Overcast](docs/media/clouds/room-2.png)

Press **Shift-D** to cycle through three daylight settings. Each transition takes two seconds, even while the simulation is paused. **D** still switches to dusk. Use `.venv/bin/python realtime.py --household --mess slight --clouds random --curtains random` to vary both with **M**. Cloud cover uses a separate random stream, so the objects stay in the same places for a given layout. Shift-D takes manual control. Tab keeps the setting.

The clear default is 0 and overcast is 1. Use `env.reset(seed=3, options={"clouds":"random","layout":18})` with Apartment or VisionApartment. Read `info["clouds"]` to replay it or assign `env.unwrapped.clouds = 0.7` for the next observation. Dusk ignores cloud cover.

The renderer interpolates two directional light fields for each of three curtain positions. The sky-only field traces the same paths as the clear field without the direct solar beam. Cloud cover attenuates the beam, moves some energy into diffuse window light and changes the light returned by moving surfaces. The intensity and color curves are artistic estimates. The sun direction stays fixed. The exterior panorama and fixed reflection probes are recolored, so the city retains some photographed shadows.

[Head camera](docs/media/clouds/taku-head.png) · [SO-101 bench](docs/media/clouds/so101-bench.png) · [PiPER wrist](docs/media/clouds/piper-wrist.png)

Run `.venv/bin/python cloud_check.py --movie` to record the change, test five curtain positions and compare clear-day replay and dusk. Run `.venv/bin/python cloud_check.py --cameras` for two live RGB views per robot and seeded replay. The rendering comparisons allow one 8-bit level for GPU rounding.

[Rain on the window](docs/media/Rain.mp4) · [Dry](docs/media/rain/dry.png) · [Wet](docs/media/rain/wide.png) · [Close-up](docs/media/rain/detail.png) · [Dusk](docs/media/rain/dusk.png) · [Taku left](docs/media/rain/head.png) · [Taku right](docs/media/rain/head_right.png)

Press **W** to face the window. **Shift-W** switches between a seeded wet pane and instant dry glass. To watch rain under overcast light, run `.venv/bin/python realtime.py --household --rain 1 --clouds 1 --layout 18`. Use `--rain random` to vary the rain independently of the clouds. Half the layouts are dry on average. A fixed rain setting from 0 to 1 sets relative intensity. Rain is off by default. The same options work with `env.reset(options={"rain": 1, "clouds": 1, "layout": 18})` in a detailed apartment. Use `info["rain"]` for the resolved setting and `env.unwrapped.set_rain(0)` to clear the glass.

The exterior holds up to 25,500 falling drops in a 4 × 6 × 6 m volume. Larger drops fall faster and a changing crosswind tilts their tracks. The volume wraps at its boundaries. Each drop that crosses the plane inside a pane transfers its volume to a hemispherical bead. The solver excludes the sash and frame. A projected 6 ms exposure gives each camera its own view of the same trajectories. Distant buildings lose contrast with rainfall. The skyline and haze use approximate depths. Cloud cover controls the room lighting separately.

Water moves on the outside surface in 5 ms steps. Smaller beads stay pinned until they grow heavy enough to slide. Moving drops merge, leave satellites and drain at the frame. The simulation approximates adhesion, drag, evaporation and loss to thin film. A 40,000 drop limit bounds the workload. The live renderer refracts the skyline using a filtered map of the drops, including in reflected window views. Space freezes the drops with the rest of the simulation.

Run `.venv/bin/python rain_check.py --movie` for a six-second close-up at normal speed spanning daylight and dusk, with the rest of the apartment held still. The checks isolate merging and runoff, compare the opaque depth masks and verify that a simulation step advances the pane once. Use `--camera` to check stereo parallax from a staged Taku pose and the reflected window in the tiles. Use `--long` for two simulated minutes of heavy rain. Compare [beads alone](docs/media/rain/beads-only.png) and [beads with falling rain](docs/media/rain/dusk.png) at identical exposure and simulation time.

[Watch the window study](docs/media/Window-Study.mp4) · [Day](docs/media/Window.png) · [Dusk](docs/media/Twilight.png) · [SO-101 camera comparison](docs/media/Bench-Wall.png)

[Moving window view](docs/media/Parallax.mp4) · [Day](docs/media/parallax/after-0.png) · [Twilight](docs/media/parallax/after-6.png)

The live window uses an off-axis reflected camera and a 640 × 512 reflection buffer that follows the robot and furnishings. A 5 mm sheet model estimates Fresnel transmission and the offset between front and rear reflections. Specks and edge residue stay fixed on the glass.

The 8K panorama uses estimated depths of 12 m for the rooftop, 34 m for the office and 185 m for the lower streets. Mountains and sky stay at infinity. Newly exposed strips borrow nearby pixels, so steep angles can stretch or repeat details. The city has no simulated traffic. Twilight uses the same skyline relit with the evening sky and manually registered luminous windows. Run `.venv/bin/python parallax_check.py --movie` to measure motion on the GPU and reproduce the views. If replacing the panorama, update the silhouettes in shaders/exterior.glsl and sky.py together.

[Draw the curtains and watch the table](docs/media/Curtains.mp4) · [Open](docs/media/curtains/open/0.png) · [Half](docs/media/curtains/half/0.png) · [Drawn](docs/media/curtains/closed/0.png)

Run `.venv/bin/python realtime.py --mess busy --layout 18 --curtains random` to vary the opening with each layout. Press W for the window or T for the table. V takes manual control, including while paused. A number from 0 (open, default) to 1 (drawn) sets the initial closure. The same setting works in `env.reset(seed=3, options={"layout":18,"curtains":"random"})` and the resolved value is in `info["curtains"]`. Set `env.unwrapped.curtains` to change the next frame without resetting.

Each panel gathers 1.72 m of linen onto eight sliding rings. The fabric is animated geometrically and has no grasp or collision response. It casts direct solar shadows. Sky light uses an estimate of transmission across eight source tiles. Indirect daylight blends three baked fields, and glossy reflections approximate the drawn area over fixed probes. Run `.venv/bin/python curtain_check.py --movie` for the comparison and robot camera checks.

The viewer and RGB cameras integrate the four clear panes separately through the linen. Each pleat limits the view of the sky on either side. Direct sun uses the window shadow map, and overlapping yarns attenuate backlight at grazing angles and along folded hems. The visibility calculation uses horizontal slices and estimates diffuse scattering between folds. Run `.venv/bin/python window_demo.py` to record a moving view with the time of day switched at the closest point.

The live viewer opens in daylight. Press Space during the lift, then B to isolate the effect of the bounced light on the same pose. Compare [direct window light](docs/media/direct.png), [daylight with bounce](docs/media/gpu0.png) and [evening](docs/media/night.png). D changes the time of day without moving the camera.

[Compare overlapping shadows against a ray-traced reference](docs/media/Sunlight.png) · [Close-up](docs/media/solar/after-edge2.png)

Direct sun uses a cached 2048 × 2048 map of the window reveal and a live 4096 × 4096 map of room geometry. The live renderer tests 64 directions across a 0.533° solar disc. Each direction must clear both the window and the nearby obstruction. This keeps a sharp contact shadow inside the broader transition at a glazing bar. The filter still estimates one average distance for blockers on the room side, so multiple nearby objects can affect one another’s softness. Geometry beyond the static split at x = −3.215 m is assumed fixed.

Run `.venv/bin/python solar_check.py` to sample 1,000 points across a 25 cm line on the table at 13 cube placements. Each point is checked against 1,024 Embree rays using the same scene pose. The test measures the fraction of the sun visible before material shading and exposure. Each profile must have mean absolute error below 0.008 and 95th percentile error below 0.04. Each triplet in [the diagnostic strips](docs/media/solar/after-coverage.png) shows the ray reference, the live shader and four times the absolute difference.

[Original daylight](docs/media/sky/before-0.png) · [Window light](docs/media/sky/after-0.png) · [Kitchen](docs/media/sky/after-2.png) · [Taku head view](docs/media/sky/after-4.png) · [Dusk](docs/media/sky/after-5.png)

Diffuse window light uses eight 896 × 896 depth views across the inside of the window. Each sample tests its own sightline and weights the light by the angles at the window and receiver. A fixed depth layer stores immovable geometry. The arm, loose objects and deforming fabrics update the visibility each frame. Both the visible surface and the moving bounce samples use this estimate. The upper row represents open sky and the lower row represents light from nearby roofs. The intensities and fixed daylight white balance are artistic choices. Very close to the reveal, rays outside the shadow views assume full visibility. Eight samples can leave visible steps in partial shadow.

Run `.venv/bin/python skylight_check.py` for a daylight and dusk comparison and a [tabletop visibility check](docs/media/sky/after-visibility.png). From left to right the panels show a single shadow ray with a 35% fill floor, the 384-ray reference, the live estimate and absolute error. The check covers 26,880 points 1 mm above the tabletop in busy layout 18, including regions beneath objects. Error is relative to the unoccluded sky contribution at each point, before exposure, bounce and material shading. The comparison isolates diffuse window visibility.

The static interior supplies up to three diffuse bounces. Embree traces 512 paths at each of 15,750 locations and tests visibility to the sun and sky. Six directional irradiance values per location are filtered and sampled in world space at runtime. The bake uses mean material colors and includes the full-height walls and window trim. The moving arm and cube receive this light and cast live shadows. They do not contribute to the baked field. The indoor fixtures and exposure are art-directed.

Compare offscreen reflectors in [daylight](docs/media/Offscreen-Bounce.png) and [evening light](docs/media/Offscreen-Evening.png). The left column shows the calibration setup. The right column looks at the adjacent wood with the entire cube below the frame. Run `.venv/bin/python transfer_check.py` to reproduce the test. It temporarily changes the cube pigment from orange to cyan, checks color falloff on the wood and verifies that the field can be shared between views. Separate trials isolate diffuse daylight and the indoor fixtures. Removing the light sources or disabling the field must eliminate all color differences in the cropped view.

For direct sun, `transport.py` renders the fixed room and the moving objects separately from the window’s light direction. Each intercepted beam adds a diffuse bounce at the moving surface and subtracts the displaced contribution at the static one. The subtraction is capped by the baked light. Six directional values at each point in a 112 × 96 × 48 grid cover the apartment. The head, bench and wrist views share this field. The renderer evaluates nearby reflectors directly within 5 cm to preserve detail around the jaws and small objects.

For diffuse window light and indoor fixtures, the renderer tracks surface samples on moving meshes. Points keep the same triangle and barycentric weights through each motion, including when a pillow cover deforms. Each point carries the area it represents on the original mesh. The GPU evaluates the window, ceiling fixtures, paper lamp and under-cabinet strip using the same source definitions as the visible surfaces. It distributes the reflected energy into the shared grid. A second 112 × 96 × 16 grid with 18.75 mm spacing preserves color detail around the table and grippers. The grids overlap with distance weighting.

These are short-range, single-bounce estimates. The sun uses a 120 × 120 light map and a 50 cm cutoff. The remaining lights use a 31.25 cm cutoff. The worktop blocks transfer across its slab. Other intervening geometry can still leak bounced light, and fine features can flicker between samples. The light reflected by static walls and trim from indoor lamps remains approximate. Use `Camera.world_bounce = False` to disable the moving-object field.

[Compare the paper lamp before and after](docs/media/Paper-Lamp.png) · [Inspect the six camera views in daylight and at dusk](docs/media/Light-Cameras.png)

[Original leaf edges](docs/media/plants/before-leaves.png) · [Updated edges](docs/media/plants/after-leaves.png) · [Backlit leaves](docs/media/plants/after-window.png) · [Kitchen](docs/media/plants/after-kitchen.png) · [Succulent](docs/media/plants/after-table.png) · [Terracotta](docs/media/plants/after-pot.png)

The live plant materials use the supplied normal and roughness scans. Light passes through the two broadleaf species using the same window visibility and sun shadows as the room. The JPEG leaf atlases have black backgrounds, so `foliage.py` estimates opacity from colour. The live views, shadow passes and sampled light transfer use this estimate. Window transmission, cutout edges and mineral traces on the clay are approximations. The three larger plants have fixed pots with shaped side contacts. Each of their 133 scanned leaves pivots with its stalk on two damped spring axes. Gravity compensation preserves the scan as the resting pose. A convex hull for each blade and a narrow capsule for its stalk let a passing object deflect individual leaves. The stalks bend at the root only. Leaves pass through one another and the spring and mass estimates have not been calibrated against real plants.

[Kitchen leaf contact](docs/media/Leaf-brush-28.mp4) · [At rest](docs/media/plants/brush-28-0.png) · [Deflected](docs/media/plants/brush-28-15.png)

Run `.venv/bin/python canopy_check.py` for a simulated Option-drag and contact checks on the kitchen, window and sofa plants. Add `--movie 28` to film just the kitchen check. A force guides the wooden cube through MuJoCo while the robot stays at its starting controls.

Run `.venv/bin/python plant_check.py --head` to compare masked and opaque shadow silhouettes, render the plant views and check day-to-dusk replay from Taku’s [staged head camera](docs/media/plants/head-day.png).

[Watch the succulent bend and recover](docs/media/Rosette.mp4) · [Contact](docs/media/plants/press-17.png) · [Released](docs/media/plants/press-45.png)

Option-drag a leaf on the tabletop succulent to flex it. The 510 g plant has a narrower foot than rim. Its 38 leaves each rotate about two damped spring axes at their roots. A push can rock or tip the pot. The leaves use convex contacts against external objects. They cannot curl along their length, collide with one another or detach. Spring constants, masses and friction are estimates.

Run `.venv/bin/python rosette_check.py --check --movie` to compare the four pots with their scans, test manual leaf deflection in all three robot scenes and film a force-guided cube brushing across the leaves. This contact test advances MuJoCo only, with the robot at its starting controls.

### Contact light on the parquet and rug

[Taku before](docs/media/ground/before-base.png) · [After](docs/media/ground/after-base.png) · [Turned](docs/media/ground/after-turned.png) · [Raised for inspection](docs/media/ground/after-lifted.png) · [Table legs](docs/media/ground/after-table.png) · [Room](docs/media/ground/after-room.png)

The floor and rug sample how much diffuse light the robot base and dining table block. The chassis field moves with Taku and blends between contact, 75 mm and 240 mm of clearance. The table field includes the aprons and rounded legs. Direct sunlight retains its separate live shadow. The base uses the steering angles at rest and assumes a nearly upright chassis. Clearance above 240 mm fades the last field out by 780 mm. The two bench arms use the table field alone.

Run `.venv/bin/python floor_visibility.py` to regenerate `assets/live/floor_visibility.png` after mesh changes. Each of the four channels uses 192 cosine-weighted rays per texel. Run `.venv/bin/python floor_visibility_check.py` to test wheel and leg positions, compare five views with and without the fields and check the effect of lifting the chassis at a fixed camera pose. The test prescribes the base poses.

[Parquet before](docs/media/parquet/before-room.png) · [After](docs/media/parquet/after-room.png) · [Window light](docs/media/parquet/after-window.png) · [Dusk](docs/media/parquet/after-dusk.png) · [Rolling reflection](docs/media/Parquet.mp4)

The viewer and RGB cameras render a second view from below the parquet when the floor enters the camera frustum. The 768 × 672 reflection map stores linear radiance and height above the floor. The blur varies with height, viewing angle, scanned roughness and fixed wear along walking paths. The reflection follows furniture, curtains, robots and loose objects. The finish is an optical approximation and leaves floor friction unchanged.

[Moving view](docs/media/Window-on-parquet.mp4) · [Open](docs/media/parquet/pane-open.png) · [Half drawn](docs/media/parquet/pane-half.png) · [Closed](docs/media/parquet/pane-closed.png) · [Twilight](docs/media/parquet/pane-twilight.png)

The reflected views of the backsplash, parquet, walnut, stone and glass cooktop use the exterior panorama, skyline depths and glass transmission from the direct window view. Each uses its own reflected camera position. The frame, furnishings and moving curtains occlude the view through the glass. The reflected view omits a further reflection of the room in the window itself. Run `.venv/bin/python pane_check.py --movie` for a camera move through a fixed scene and a check of the visible pane area and radiance in the floor buffer.

Run `.venv/bin/python parquet_check.py --movie` to render six fixed views, check the mirror projection and compare the reflected height against a rolling ball at three points. The ball starts with a prescribed spin and velocity and rolls under MuJoCo contact. This short test does not advance the separate cloth and fluid solvers.

[Original rug](docs/media/rug/original-0.png) · [New living room](docs/media/rug/pile-0.png) · [Wool close-up](docs/media/rug/pile-3.png) · [Throw shadow](docs/media/fringe/pile-hem-18.png) · [Taku head camera](docs/media/rug/head.png) · [5 kg medicine ball drop at one-eighth speed](docs/media/Rug-drop.mp4)

[Rolling ball](docs/media/Rug-tracks.mp4) · [Fresh track](docs/media/rug/track-fresh.png) · [After 69 seconds](docs/media/rug/track-recovered.png)

The detailed simulation samples contact forces and slip at 50 Hz to vary wool shading in a 228 × 380 grid. Marks fade to about 37% of their strength after 23 seconds without load. This recovery time is an estimate. Reset clears the marks. They affect RGB images and leave contact forces unchanged. A depth map with 2 mm spacing follows the lifted throw and its fringe to shade the rug.

The live rug follows the photographed pattern inside its irregular borders. Both ends have 248 bundles of four strands. Each bundle fans out over the parquet and shades the floor. The rug has a fixed 1.90 × 3.16 m footprint with 10 mm of compliant contact. The surface follows local indentation under the basket and medicine ball. Contact stiffness, damping and yarn dimensions are estimates. The rug cannot slide or fold, and individual threads have no collision bodies.

Run `.venv/bin/python rug_check.py --check` for mesh and drop tests at 0, 5, 15 and 30 cm. Use `--tracks` for a rolling test and recovery comparison at a fixed final pose, `--movie` for the 15 cm drop, `--camera` for a Taku RGB observation with the base and head staged facing the sofa, or no flags for room and detail views. The drop test places the ball above the rug, then advances MuJoCo at 1 ms steps without the separate cloth and tea updates.

[Loaded basket](docs/media/wicker/after-0.png) · [Braided rim](docs/media/wicker/after-1.png) · [Rubber panels](docs/media/wicker/after-2.png) · [Basket slide at quarter speed](docs/media/Basket-slide.mp4)

Option-drag the basket or the ball independently. Press **M** in a slight or busy layout to change the basket position and angle along with the ball’s starting position and orientation. The basket is 1.08 kg in the simulation. Its base is flat for stable support and its sides use 20 tapered convex sections fitted to the wicker scan. The reeds are rounded in the renderer and share one rigid body. Small items cannot thread through the gaps. The medicine ball has a spherical 120 mm contact radius. Its panel seams, valve and stamped mass marking affect appearance only. Rolling resistance and material properties are estimates.

Run `.venv/bin/python wicker_check.py --check` to test viewer selection, 400 layouts, settled drift, visible gaps and a loaded slide. Use `--movie` to film a 138 N external push lasting 90 ms on busy layout 18, or no flags for tidy close-ups. The push advances MuJoCo at 1 ms steps with no separate cloth or liquid updates.

The floor lamp uses two warm sources behind textured paper with 32 hoops. Both share a shadow estimate from the center of the shade. Six overlapping views cover the room. One depth atlas holds the fixed architecture and another updates for moving links, doors, textiles and cushions. Nearby blockers cast tighter shadows. The renderer separates the lamp hoops from the old rug border in the shared mesh. Only the hoops transmit light.

The live renderer estimates local occlusion and diffuse color transfer along six screen directions, sampling six distances per direction. It weights nearby surfaces by their orientation and how much of them is visible above closer obstacles. Sunlit areas retain their separate directional shadows. This adds a short-range bounce between moving surfaces, including fabric and grippers. Surfaces outside the camera image or hidden behind another object cannot contribute through this pass. The result can change with camera position. Set `Camera.local_bounce = False` to isolate this term while keeping the baked daylight field.

Run `.venv/bin/python lighting_check.py` for synchronized camera comparisons with the smooth pillow held in each gripper. It toggles local and world-space bounce independently at both times of day, verifies the moving shadow map changes while the fixed one stays constant and writes the camera grid. Columns show Taku, SO-101 and PiPER. Each pair of rows shows head or bench views above wrist views.

Two local HDR reflection maps per time of day capture the kitchen and worktable with the cabinets closed. The live renderer adjusts reflections for room boundaries, viewing angle and surface roughness. The maps omit the moving robots and loose objects. The screen-space pass can still reflect visible objects. B changes diffuse lighting only. The same shaders run in the live robot camera views.

[Inspect the sink](docs/media/Basin.png) · [Head camera](docs/media/Lighting/head.png) · [Wrist camera](docs/media/Lighting/wrist.png)

[Original faucet](docs/media/faucet/stock-0.png) · [Brushed brass](docs/media/faucet/satin-0.png) · [Moving lever](docs/media/faucet/lever-3.png) · [Aerator](docs/media/faucet/lever-4.png)

The live viewer and robot cameras share the curved brass neck, turned fittings, seals and recessed aerator in `mixer.py`. The brush direction follows the bend and the lever. Mineral residue near the foot and nozzle and wear on the grip vary with the room layout. The stem and hub render directly in the moving hinge frame, including in the light depth maps. The physics model still uses the original simplified cylinders and capsules. The static Blender export keeps its original materials.

Run `.venv/bin/python mixer_check.py` to compare the closed faucet with the reference view, check tip registration against the hinge and measure the lever shadow from the nearest strip light. This test sets the hinge angles directly and leaves the jet off. The lever contact and flow tests below exercise the simulation.

[Watch the tap and mug fill](docs/media/Faucet.mp4) · [Running water from Taku’s head camera](docs/media/faucet/head-92.png) · [Water level](docs/media/faucet/mug-92.png)

Press **K** for the sink. Option-drag the brass side lever down to increase flow or up to decrease it. Release to leave the valve at a partial opening. **Shift-K** turns the lever to full flow from closed. Press **Shift-K** again to close it and watch the last water land. Reset starts dry with the tap off. Use `env.reset(options={"tap": 0.5})` for half flow or change `env.unwrapped.tea.tap.setting` between steps from 0 to 1. Full flow is modeled at 6 L/min.

The jet narrows under gravity. Its centerline determines where it hits. An upright mug under the stream gains liquid mass, cloth takes up water locally and excess water enters the basin. The lever is a passive MuJoCo hinge with a capsule stem and cylindrical hub. A torque-limited assist turns it for keyboard, drag and Python commands. Water follows the measured hinge angle. The counterbalance, friction, mass and flow curve are estimates. The detailed state observation now includes one more joint position and velocity. Robot action dimensions are unchanged. Splash droplets take volume from the jet and land on the steel or in the open drain.

[Original drain](docs/media/steel/before-drain.png) · [Recessed basket](docs/media/steel/after-drain.png) · [Running water](docs/media/steel/after-flow.png) · [Rolled edge](docs/media/steel/after-corner.png) · [Full basin](docs/media/steel/after-running.png) · [Taku head](docs/media/steel/after-head.png)

The live viewer and RGB cameras use a pressed steel bowl, rolled rim and fixed basket with 18 rounded slots. Rigid objects and cloth use convex pieces built from the steel profile. The basket has separate contact surfaces for the flange, bridges and central cap. The slot ends are squared off in collision geometry. Small objects can pass into a closed catch well 36 mm below the basin floor.

Run `.venv/bin/python basin_contact_check.py --slide` to compare 1,632 wall and corner samples, drop 2 mm probes through the slots and onto the bridges, and [see the plate after it settles](docs/media/steel/slide.png). The probes use an isolated sink at the apartment’s 1 ms timestep. The slide gives the plate an initial velocity toward the back right corner in busy layout 18 and lets the full simulation resolve the impact.

A direct stream supplies a shallow layer above the slots. The projected opening area and average water depth determine the outflow using an estimated discharge coefficient of 0.62. The slots themselves remain open. An upright ceramic foot restricts incoming floor runoff where its projected ring crosses a grid face. The solver limits the flow area to the estimated gap above the steel and increases viscous resistance in a flooded gap. The surface ripples and air bubbles are visual approximations. Other liquid reaching the drain bypasses this layer.

Run `.venv/bin/python basin_mesh_check.py` for the mesh winding, ray checks through all 18 openings and bridges, surface volume, shutoff, and rendered views. It moves a plate to the counter and stages the head camera. The separate faucet and tea checks exercise the integrated water balance and off-center runoff.

[Watch a mug pour](docs/media/Basin-flow.mp4) · [Before](docs/media/basin/steel-0.png) · [Spreading tea](docs/media/basin/steel-100.png) · [After drying](docs/media/basin/steel-dry.png)

Run `.venv/bin/python basin_check.py --movie` for a prescribed mug tilt, volume checks and a separate 24-hour drying preview. The viewer and robot RGB shaders read the same 5 mm grid of water, tea and dried pigment. A shallow layer flows down an effective 2.4% slope toward the strainer. Small patches remain on the brushed steel and evaporate. Fresh water fades the residue locally. The slope and retention are estimates. The rendered bed is flat, wall splashes transfer to its edge and submerged objects do not displace the film. Accelerated drying resolves four seconds of flow. It estimates the remaining slow drainage only when no foot gap is below 2 mm.

[Watch the mug overflow](docs/media/Overflow.mp4) · [Filling](docs/media/steel/overflow-35.png) · [Spill](docs/media/steel/overflow-89.png) · [After shutoff](docs/media/steel/overflow-174.png)

Run `.venv/bin/python drain_check.py --movie` to reproduce the measured plate test and the fixed mug shot. The first test settles a plate under gravity, then holds it at three heights over the drain. A 120 mL pulse lands in twelve equal portions 140 mm from the center. After 1.2 seconds, 1.51 mL has drained with the plate seated, 23.20 mL with 1 mm of lift and 24.19 mL with 40 mm of lift. These are simulation results. The clearance, slope and flow coefficients have no physical calibration.

The second test holds the green mug under the nozzle and sets the valve angle directly. Incoming water mixes uniformly with the contents at capacity. Eight sectors approximate the spill around the rim. The low side receives more flow as the mug tilts. Estimated traveling waves redistribute the flow between sectors. The solver tracks rinse and displaced tea separately during flight and across the steel. The streams share a rendered surface. The liquid does not cling to the mug or handle, and the floor solver does not model a stopper, a submerged drain or back pressure from plumbing.

### Marks left by a damp cloth

[Table](docs/media/timber/sweep18-residue.png) · [Cleaned table](docs/media/timber/sweep18-clean.png) · [Counter](docs/media/timber/sweep18-counter.png) · [Cleaned counter](docs/media/timber/sweep18-counter-clean.png)

Old cup marks include curved streaks from a partial wipe. The layout determines their direction, width and curvature. A damp napkin or towel removes them along with the ring. These streaks describe past use and add no liquid to the simulation. Run `.venv/bin/python timber_check.py sweep18` to isolate each mark by clearing its wipe field, then compare that view with the mark disabled.

### After breakfast

[Table](docs/media/residue/table.png) · [Counter](docs/media/residue/kitchen.png) · [Dried tea](docs/media/residue/cup-18.png) · [Plate in layout 18](docs/media/residue/plate3-18.png) · [Layout 37](docs/media/residue/plate3-37.png)

**E** opens the tea setting. Use **M** to change the layout or **Shift-M** to cycle through tidy, slight and busy. Slight leaves a little food on one plate. Busy adds a second used dish. Each has its own curved scrape, fork tracks and flecks of food. Each mug has a tea line and a dried run that follows the mug as it turns. Tidy clears these marks. The plate and mug residue both respond to rinsing.

Run `.venv/bin/python residue_check.py` to compare wear at fixed poses. The close-ups use the same placement from busy layout 18 with different wear patterns applied for comparison. The wide shots show the complete busy layout.

### Rinsing the mugs

[Before](docs/media/rinsed/before.png) · [Jet on the rim](docs/media/rinsed/strike.png) · [After filling and overflowing](docs/media/rinsed/full.png)

Use **Shift-K** to toggle the tap. For either mug, fresh water softens the old tea line up to the sloshing liquid surface. Diluted tea works more slowly. Aim the jet at the outside of the rim to rinse one strip, or fill the cup and let the overflow run down the sides. The cleaned patches stay with the mug as it turns.

The two walls share a cylindrical grid with 128 angles and 64 heights per mug. Exposure depends on time submerged inside and clear water volume passing over each strip outside. The flow paths and removal rates are estimates. They affect the finish only. The solver still routes the full water volume, without modelling dissolved pigment or a water film attached to the wall.

Run `.venv/bin/python mug_rinse_check.py` for a prescribed rim strike, partial fill and overflow with a water balance check at every step. The comparison images replay measured cleaning on an empty mug in the original pose to make the inner wall visible. Add `--camera` for Taku's RGB comparison.

### Washing a plate

[Watch the rinse](docs/media/Plate-rinse.mp4) · [Before](docs/media/dishes/plate-0.png) · [Running water](docs/media/dishes/plate-94.png) · [After tilting and drying](docs/media/dishes/plate-174.png) · [Taku head camera](docs/media/dishes/head-washed.png)

Press **I** to stage a used plate in the sink, then **Shift-K** to start and stop the water. All five plates can collect water on their upper faces. The jet removes the most residue near impact. On a busy layout, the two stained plates retain their individual cleaning history through drying. Reset restores the original finish.

[Water moving on a level plate](docs/media/Dish-slosh.mp4) · [Wave crest](docs/media/dishes/wave-54.png) · [Same pose with level water](docs/media/dishes/wave-flat.png) · [Water motion log](docs/media/dishes/slosh.csv)

The detailed simulation uses a 96 × 96 grid per plate. Water flows across cell faces in response to gravity, plate tilt, translational acceleration and the height of the water in adjacent cells. Shallow patches encounter more drag. Forces on the plate include the weight of water at its moving centre of mass. The surface mesh, reflections, refraction and height under the tap use the computed depths. A separate film tracks retained droplets and washing. The solver measures overflow around the lip, grouping it into 16 streams.

This is a shallow water approximation. It leaves out overturning waves, rotational inertial forces, displacement by objects and horizontal fluid reaction on the dish. Near vertical, the solver releases the remaining mobile water. Washing rates, drag, glaze wetting and lip height are estimates.

Run `.venv/bin/python slosh_check.py --movie` for a prescribed 24 mm slide across the table, shown at half speed. The plate starts with 120.8 mL of still water. The check tracks the water’s centre relative to the plate for four seconds, compares two perpendicular slides and tests volume conservation. The comparison image replaces the moving water with a flat surface at the same pose.

[Lift and pour](docs/media/Plate-pour.mp4) · [Rim close-up](docs/media/dishes/pour-94.png) · [Clear spill on the counter](docs/media/dishes/counter-wet.png)

Press **I**, turn on the tap with **Shift-K**, let the plate fill briefly, then close the tap. Hold **Shift-Option** and drag the plate up. Drag sideways to tilt it. Falling rinse water can reach the sink, the table, the counter, the cooktop, the floor or cloth. Water reaching the sink counts as drained. Other surfaces retain clear puddles that affect ceramic friction, move crumbs, soak into cloth, flow off exposed edges and evaporate. The model tracks tea and rinse pools separately even if they overlap. The splash particles at the drain are visual. Airborne water tests cloth and horizontal support surfaces and can pass through other props.

Run `.venv/bin/python plate_pour_check.py --movie` to operate the same controls with a simulated pointer and measure the level lift, pour and drain. Use `--routes` for prescribed plate poses over the work surfaces, towel and front edge of the counter.

Run `.venv/bin/python dishwater_check.py --movie` for the keyboard demo, water balance, gravity load and dry comparison. The clip ends with the plate full. The check then prescribes a tilt and advances evaporation by 48 hours for the dry view. Run with `--camera` for a staged Taku head view at the sink.

[Valve after contact](docs/media/faucet/lever-3.png) · [Partial flow](docs/media/faucet/lever-0.png)

Run `.venv/bin/python faucet_check.py --lever` to test picking and dragging, contact, release and flow in the Taku, SO-101 and PiPER scenes. A block follows a prescribed path against the stem. The robots do not perform the push.

Run `.venv/bin/python faucet_check.py --movie` to test water balance, cloth interception, impact force, dilution, overflow and mug mass. The test places the empty mug under the nozzle before opening the tap.

For the offline evening presentation, open [Habitat.blend](docs/media/Habitat.blend) in Blender 4.3 or newer. Press F12 for a path-traced image or scrub frames 1–530. The meshes, lights, cloth geometry and textures are packed locally. The animation consists of recorded transforms. [Cycles camera tour](docs/media/Habitat.mp4) · [Sofa](docs/media/v2-0384.png) · [Kitchen](docs/media/v6-0384.png)

## Robot choices

[Watch the three cube lifts with synchronized wrist images](docs/media/Robot-Cameras.mp4) · [Compare surface details](docs/media/Robot-Finishes.png)

The surface comparison shows the previous renderer above the updated one. In the video, the upper views use inspection cameras. The lower views use the robot's wrist poses and field of view at the same simulation tick. Run `.venv/bin/python robot_cameras.py` on the Mac to rebuild the comparison. Each column starts 101 ticks before its controller finishes closing. The wrist feeds and viewer share the same materials and lighting.

The live renderer reads the original Taku chest texture. It estimates the finishes of the painted housings, servo cases, lens covers, metal and gripping surfaces with a GGX specular model. The two internal lenses follow the Taku optical frames. Their appearance, the surface roughness values and the printed layer spacing are illustrative. Nearby jaw collision boxes shade the cloth and tinted wooden block. The 50 mm, 65 g block has worn orange stain over a continuous wood grain. The detailed model builds its convex contact hull from the same 1.25 mm edge profile as the renderer. Multiple contact points support flat landings and grasping. This MuJoCo option applies to all convex contacts in the detailed apartment. The lightweight model keeps a box. Pores, variation in sheen and patches of exposed maple are fixed material details.

[Block before](docs/media/block/before-0.png) · [Block after](docs/media/block/after-0.png) · [Worn corner](docs/media/block/after-1.png) · [Taku wrist](docs/media/block/taku-wrist.png) · [SO-101 wrist](docs/media/block/so101-wrist.png) · [PiPER wrist](docs/media/block/piper-wrist.png)

Run `.venv/bin/python block_check.py` for matching camera views and a comparison of rendered and compiled support distances along 2,054 directions. Add `--lift taku`, `--lift so101` or `--lift piper` to save the wrist frame when the robot reaches the lift threshold and verify the subsequent placement on busy layout 18.

[Hand close-ups before and after](docs/media/Hands.png) · [Wood grain through the SO-101 wrist](docs/media/Wood.png)

Rebuild the mesh-local filtered hand normals with `.venv/bin/python edge_finish.py`. These change highlights without changing the collision mesh. The cube scripts reduce the requested squeeze on Taku and SO-101. These commands are simulation estimates.

The SO-101 base origin sits 2.4 mm above the table. The PiPER origin is flush with it. The controller accounts for those offsets during inverse kinematics. Each desktop `--check` measures the lowest vertex against the tabletop before running a lift.

[SO-101 lift](docs/media/so101.mp4) · [PiPER lift](docs/media/piper.mp4) · [Taku cloth pickup](docs/media/Pinch.mp4) · [SO-101 cloth pickup](docs/media/so101-Pinch.mp4) · [PiPER cloth pickup](docs/media/piper-Pinch.mp4)

### Finger shadows

[PiPER with the local term off](docs/media/hand-light/piper-off.png) · [On](docs/media/hand-light/piper-on.png) · [Taku wrist](docs/media/hand-light/taku-wrist-on.png) · [SO-101 wrist](docs/media/hand-light/so101-wrist-on.png) · [PiPER wrist](docs/media/hand-light/piper-wrist-on.png)

Each finger carries a 64³ grid of diffuse visibility in its own moving frame. Each cell traces 192 directions against the rendered link and stores six cosine-weighted estimates. Both Taku hands use the same pair of grids. The viewer and robot RGB cameras sample the grids on nearby fabric, wood, ceramics and other props. The effect fades over 45 mm. Direct sunlight uses its own shadow maps.

Run `.venv/bin/python hand_light.py` after changing finger meshes or their rendered fit. Run `.venv/bin/python hand_light_reference.py` to compare the stored fields with 4,096-ray estimates at 144 locations per finger, 2 to 25 mm from the surface. Mean absolute error in the fraction blocked ranged from 2.0 to 2.5 percentage points across six fields. One Taku sample differed by 21.3 points. The comparison measures local visibility before shading. Overlap between different fingers is approximated by multiplying their visibility factors.

Run `.venv/bin/python hand_light_check.py` for fixed joint poses over a stationary napkin and the bare table. The test uses inverse kinematics to place the nearest visible finger vertex about 1 mm above the cloth. It checks wrist RGB changes, a raised pose and the decline in shading over wood after lifts of 12 and 30 mm. The SO-101 and PiPER cloth pose solver accepts additional clearance in metres through `relief`.

[SO-101 mount](docs/media/mount/so101-detail.png) · [PiPER mount](docs/media/mount/piper-detail.png) · [SO-101 bench view](docs/media/mount/so101-bench.png) · [PiPER bench view](docs/media/mount/piper-bench.png)

The viewer and RGB cameras show four countersunk socket screws on the SO-101 and four socket heads with washers on PiPER. These visual parts fit the holes in the source meshes. Both arms remain fixed in MuJoCo. The model omits threads, preload and joint flex. The mounting plates cast local diffuse shadows on the table using 384 cosine-weighted rays per texel. Only the stationary links contribute to this extra field.

Run `.venv/bin/python bench_mount.py` to rebuild the two mount textures after a geometry change. Run `.venv/bin/python bench_mount_check.py` to check the bore centers and seat heights against the original meshes, compare contact lighting and capture both bench views.

The desktop arms mount at the same worktable location. Each has a reachable cube start. The 50 mm cube starts 29 cm horizontally from the SO-101 base and 42.3 cm from the PiPER base. These distances are test placements. The desktop test checks for opposing finger contact, a lift of at least 5 cm and a settled return within 2 cm of the start. Taku retains its separate tray task. Each demo uses actuator commands and contacts. There are no learned policies or hardware commands.

Launch a model directly with `.venv/bin/python realtime.py --robot so101` or `.venv/bin/python realtime.py --robot piper`. Append `--check` for the lift test or `--movie` for a recording. For images in Python use `VisionApartment(robot="piper")` or `VisionApartment(robot="so101")` and read `bench`, `wrist` and `joints`. The bench cameras and PiPER wrist mount are virtual additions. The SO-101 uses its model's wrist camera. The camera rolls with the wrist. Confirm camera and gripper options separately when buying hardware.

The two additional robot descriptions and meshes come from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/0b8773ab17a2472e819ac366cd9f73d4df352435). The [SO-101 license](assets/arms/robotstudio_so101/LICENSE) and [PiPER license](assets/arms/agilex_piper/LICENSE) are bundled. `fetch_arms.py` restores missing files. `arms.py` configures the mount, cameras, simulation timestep and waypoints at load time. The models approximate hardware. The seller configurations may differ.

## Live textiles and kitchen

[See a blanket lift, pillow drop, drawer and cabinet](docs/media/Interaction.mp4). The recording runs the same picking and force controls as the viewer. Run `.venv/bin/python interact.py` to regenerate it and test the interactions. The robot holds its commands during manual manipulation.

The blanket uses 2,209 particles and the napkin uses 289. Both fabrics check nearby pairs of edges and separate them along their common normal using the previous substep to preserve the side of contact. Stretch, shear and bend links work with particle separation and signed vertex-to-face collision corrections. `settle.py` starts from a clean sheet and saves the folded rest pose. Rendered surfaces interpolate between simulation nodes. `folds.py` checks the physical blanket for edge/face crossings over a pull and release. These discrete checks cannot rule out every intersection, especially during fast manipulation. Detailed obstacles use simplified bounds.

[Watch the smooth pillow transfers with synchronized wrist views](docs/media/Pillow-Cameras.mp4). Rebuild with `.venv/bin/python robot_cameras.py --flat`. All columns align at jaw closure. Each shorter sequence holds its last frame while the remaining arms finish.

[Compare all six camera images](docs/media/Pillow-Cameras.png) from a smooth pillow lift. The columns show Taku, SO-101 and PiPER. Each top image is the head or bench view and each lower image comes from the matching wrist. The camera poses follow the simulated mounts. They are not calibrated to individual physical units.

[Compare all three pillow lifts](docs/media/Pillow-Lifts.mp4) · [SO-101](docs/media/so101-Pillow.mp4) · [PiPER](docs/media/piper-Pillow.mp4) · [Taku](docs/media/taku-Pillow.mp4)

[Compare the three grasps close up](docs/media/Grasps.mp4). To render a single view use `.venv/bin/python pillow_closeup.py --robot so101`. Each cover triangle is split into four for display. Curved midpoints, piping and stitches are visual details. The simulation uses the original sewn mesh.

[Watch the off-center comparison](docs/media/Off-Center.mp4) · [SO-101](docs/media/so101-flat-Pillow.mp4) · [PiPER](docs/media/piper-flat-Pillow.mp4) · [Taku](docs/media/taku-flat-Pillow.mp4)

**Shift-H** loads a smooth cover with no raised tuck. The pillow starts 18.5 mm to one side of the approach line. For the SO-101 it also starts 78 mm farther from the mount, letting the curved jaw gather the outer panel. PiPER and Taku pinch closer to the middle. Use **Tab** to change robots or **H** to restore the tuck. The controller uses known placements. These runs do not test perception or arbitrary poses. For the same scene use `bench_pillow=True, flat=True` on Apartment or VisionApartment, or pass `--flat` to pillow_demo.py.

During a pinch the simulator updates the spring every 4 ms and applies both sides of the force at the contact point, so an uneven grasp produces a moment. Shell displacement adds strain-dependent folds and corner sag. The `load` field estimates cover tension in newtons. `contact_z` reports signed vertical robot contact on the filling, and `support_z` averages the combined vertical contribution over the control step. If a finger compresses the filling from above, the tension alone can exceed the pillow's weight.

Press **H** for an 18 × 16 cm, 90 g cushion placed on the table with a raised central tuck. Press **R** to return to the cube scene or **G** for the napkin. The viewer recompiles the scene on entry and exit so the added free body and 24 filling joints stay out of the standard observation. In Python use `VisionApartment(robot="piper", bench_pillow=True)` or `Apartment(robot="taku", bench_pillow=True)` and reset normally.

[Watch the 12° SO-101 release](docs/media/Pillow-Landing.mp4) · [Drop measurements](docs/media/Pillow-Drops.csv) · [Current transfers](docs/media/Pillow-Settling.csv)

The 90 g tabletop pillow uses eight convex filling sections sampled from the smooth cover. Adjacent sections overlap slightly at their internal cuts to accommodate shear. Opposite fabric panels resist inversion along the local thickness direction. Corner sag fades over the last 25 mm above rigid supports. The SO-101 lowers its curved tip 2 mm farther for the prepared tuck.

Run `.venv/bin/python pillow_drop.py` to isolate the filling, tendons and worktop from the SO-101 scene. The fixture releases the pillow from 80 mm of clearance at five angles around each horizontal axis. It checks tilt after two seconds, stability through three seconds and collision overlap. Contact compliance allows some penetration. These are internal simulation checks without measured real-world reference data.

The transfer sweep reports success at retraction and after another 30 physics control steps (0.6 s) with unchanged joint targets. With contoured filling, 21 of 27 trials passed at retraction and 26 passed after settling. The SO-101 missed at (−12, +8) mm and −20°. Misses terminate early. The previous box model completed 25 at retraction. The earlier contact comparison below uses those box sections.

[Watch the SO-101 grasp comparison](docs/media/Pillow-Contact.mp4) · [Inspect the 27 placements](docs/media/Pillow-Sweep.csv)

The comparison shifts the smooth pillow 5 mm along world X with identical actuator commands. The updated solver tests both jaws against a common point on the cover. It samples triangle interiors, edges and vertices, then checks whether jaw pressure can sustain the initial tension. The three barycentric weights stay fixed on that patch during the grasp. The shell constraint and the filling load use that same material point. A damped spring distributes tension through the eight filling sections using the same weights as the deforming shell. The gripper receives the opposite load. Exceeding the friction estimate or the 29 mm extension limit breaks the pinch. The grasp and contact parameters are simulated estimates. Each arm follows scripted actuator commands at a known placement. The 680 g sofa pillows have the same cover coupling. The separate two-arm test below uses a side squeeze.

Run `.venv/bin/python pillow_sweep.py --robot so101` for the smooth pillow placement sweep. The controller receives the usual start pose while the physical pillow and its cover move together. Each row reports the arm, X and Y changes in mm, yaw in degrees, result, peak clearance in mm, held ticks, horizontal travel in mm, settled ticks, maximum attachment error in mm and the pass flag at retraction. With the earlier box filling, seed 3 gave 17/27 completed transfers with vertex contact and 25/27 with surface contact. Both remaining SO-101 cases lifted. At +12° the pillow landed on edge. At +20° with a (+12, −8) mm translation, the pillow moved 21 mm. Success requires over 8 mm of clearance, over 35 mm of horizontal travel, 20 consecutive settled ticks within the height limits and no slip.

Run `.venv/bin/python pillow_demo.py --robot so101 --check` with each of `taku`, `so101` and `piper`. The checks measure filling clearance, suspended load, horizontal travel, release and settling, sample the cover for intersections, and repeat with a deliberate miss and a 6 N downward pull on one corner once the filling clears the table by 35 mm. Omit `--check` to record the lift and wrist views.

### Two-arm sofa transfer

[Watch the full transfer](docs/media/Taku-Sofa.mp4) · [Inspect the forces at 50 Hz](docs/media/Taku-Sofa.csv) · [See the onboard views](docs/media/Taku-Views.png)

Press **J**. Taku starts beside the sofa, reaches through the gap between the pillows with both wrists nearly straight, then rotates them inward during the lift. It pulls the plain pillow clear of the backrest, moves sideways and releases it. The actuators follow a scripted path for this placement. The lift relies on simulated friction and compression. The test rejects a cover attachment or drag assist. Only Taku has two arms here. The SO-101 and PiPER demos use the 90 g tabletop pillow.

Run `.venv/bin/python sofa_transfer.py` to film it. Use `--check` for both the lift and a control with the left arm parked, `--single` for the control alone or `--views` to regenerate the camera grid. Columns are head, right wrist and left wrist. Rows show approach, hold and retreat. The controller does not consume camera images.

The test counts consecutive 20 ms samples with opposing arm forces, no other load-bearing contacts on the filling and both cover and filling more than 25 mm above the unloaded seat plane. It checks vertical support against the pillow weight during the steady hold, checks for cover crossings and requires a settled release within 30 mm of a target 80 mm sideways. The CSV reports horizontal error in meters and the summed normal force in newtons between the robot and the neighboring pillow filling. The replay check requires zero sampled robot contact force on the neighboring filling. Both the transfer and the parked-arm control check the handled cover for self-intersections. The control measures clearance independently of the two-arm grasp criterion.

When the cover is free of pinch and drag constraints, the solver compares each triangle’s projected area with the corresponding triangle on the deformed filling. Below 35% it moves the three vertices apart before resolving collisions. This resists the localized folds that turned inside out under a single wrist. It is an approximate constraint. The friction and stuffing properties still need calibration against a physical pillow.

[View the sofa](docs/media/Sofa.png) · [Lift and release each full-size pillow](docs/media/Sofa-Motion.mp4) · [Compare the 5 kg press](docs/media/Sofa-Pressure.mp4)

[Earlier seam](docs/media/weave/before.png) · [Current seam](docs/media/weave/side.png) · [Stitch detail](docs/media/weave/cord.png) · [Patterned cover](docs/media/weave/pattern.png) · [Head camera](docs/media/weave/head.png) · [Right wrist](docs/media/weave/wrist.png) · [Left wrist](docs/media/weave/wrist_left.png)

Every pillow maps the weave along curved rows and columns of the relaxed fabric, including the raised tuck on the small pillow. Neighbouring yarn lengths are smoothed across each panel while preserving the measured mean spacing of every strip. Both faces use the same spacing so the pattern meets at the welt. The shader filters crossing strands and irregular yarn thickness as the camera pulls away. Compressed seams gather into small ridges on the rendered panels, limited to 2.6 mm inward and 1.5 mm outward. They follow the live strain field without changing contact geometry. The tabletop pillow has no added seam displacement. Run `.venv/bin/python cover_cut_check.py` to check both tabletop cuts and all three sofa covers for reversed coordinates, shear and uneven yarn spacing.

[Sofa in window light](docs/media/sky/pile-1.png) · [Pressed cushion](docs/media/welt/cut-final-sofa-54.png) · [Earlier tabletop weave](docs/media/welt/cut-before-grip-274.png) · [Remapped weave](docs/media/welt/cut-final-grip-274.png) · [PiPER wrist](docs/media/welt/cut-final-wrist.png)

For the throw, cushions and pillow covers, the live material pass estimates grazing sheen from the sun, each of the eight visible window samples and the room fixtures. The Charlie distribution and Neubelt visibility use the local cloth normal. The renderer uses a coloured fibre tint and reserves a small fraction of diffuse light for sheen. The parameters are visual estimates. The indirect light field remains diffuse. The two plain oatmeal covers no longer use the patterned pillow’s scanned normal map.

Run `.venv/bin/python weave_check.py --capture` for matched close-ups during the drop. Omit the flag to reuse the saved pose. The check compares mean texture scale per strip, tests the cord and exercises stretching and compression on the three sofa pillows. It checks for flipped triangles and movement of the seam or physical nodes. Use `--cameras` to capture the three Taku RGB observations at the start of the transfer.

[Original edge](docs/media/welt/before-detail.png) · [Raised cord](docs/media/welt/sewn-detail.png) · [Under load](docs/media/welt/sewn-sofa-54.png) · [Recovered](docs/media/welt/sewn-sofa-138.png) · [PiPER lift](docs/media/welt/sewn-grip-360.png) · [Wrist view](docs/media/welt/sewn-wrist.png)

Each loose pillow has a fabric-covered cord along the joined panels. A closed mesh follows the seam through 96 shared physical nodes and 96 interpolated midpoints. Its diameter tapers at sharp bends. The assumed diameter is 4.3 mm for the sofa cushions and 2.1 mm for the small pillow. The cover solver uses the outer projection of the cord for obstacle clearance at the 96 nodes. The cord has no independent mass, bending stiffness or separate grasp constraint. Thread and needle indentations are filtered shading details.

Run `.venv/bin/python welt_check.py --record` to repeat the 5 kg press and PiPER pinch. Omit `--record` to reuse saved poses. The test checks the cord for open edges, reversed triangles, incorrect normals and excessive offset. It also pushes a seam node and a panel node against a test box and measures clearance. The original edge views predate the new clearance.

[Cover under pressure at half speed](docs/media/Cover-pressure.mp4) · [Without fine folds](docs/media/creases/pillow0-54-plain.png) · [With fine folds](docs/media/creases/pillow0-54.png) · [After release](docs/media/creases/pillow0-138.png) · [PiPER wrist](docs/media/creases/pillow3-360-wrist.png)

The renderer compares the current fabric with its relaxed shape along four directions on each sewn panel. Where the material shortens, narrow folds deepen across the compressed direction. Their positions stay fixed in the fabric as it moves. These fine folds change lighting and color. The larger silhouette, contact forces and grip still come from the existing cover and filling solver. Fold width, depth and onset are estimated.

Run `.venv/bin/python crease_check.py --record` to simulate the sofa press and PiPER smooth-cover pinch, save poses and render comparisons. Omit the flag to inspect the saved poses. Use `--movie` for the 150-frame sofa test. The [pressure log](docs/media/creases/press.csv) gives the median, 90th and 99th percentiles of the maximum directional shortening on the front panel at each tick. These values measure changes in local distances across two mesh edges, including bending.

Each 680 g sofa pillow has eight independently moving convex sections. The shape comes from the same sewn surface used for rendering, including the depth profile derived from the Poly Haven throw pillow scans. Each section has three sliding axes. Springs between neighbors resist shear and a volume spring lets compressed sections bulge outward. The blanket and other covers use the convex faces for contact. Four 4 mm depth maps render contact shadows in both directions between the fabrics and compressed upholstery. They affect lighting only.

Press **P** to lower a guided 5 kg ball onto the left pillow and lift it away. The motion clip uses the viewer's drag control on each pillow. Rebuild with `.venv/bin/python sofa_motion.py`. Run `.venv/bin/python sofa_fit.py` to check starting overlap, hull planes, settling, cover intersections and surface fit. The fit check compares the outermost cover and collider points along 512 directions at reset. This measures the outer envelope only. A convex section still spans narrow folds and local indentations.

Run `.venv/bin/python pressure_demo.py --check` to test 5, 2.5 and 1 kg equivalent loads, rebound and cover intersections. Lighter loads use an upward counterforce on the same ball, so only static weight is equivalent. The test measures spacing between internal sections in the pillow frame, not external pillow thickness. It checks the ordering of the three deflections and limits residual oscillation under 5 kg. These are simulation checks with estimated parameters. Physical validation would require force, indentation and recovery measurements from a reference pillow.

[Settled napkin](docs/media/folds/after-18-0.png) · [Hem at table height](docs/media/folds/after-18-1.png)

Run `.venv/bin/python fold_check.py` to render four layouts and verify support, fold recovery and repeatability. The 17 × 17 simulation grid stores a preferred bend in each yarn direction. The renderer interpolates a 33 × 33 surface with a rounded hem and separate underside. The two sides share one physical sheet.

Run `.venv/bin/python grip_demo.py --robot so101 --check` with `so101`, `piper` or `taku`. Add `--mess busy --layout 18` to try the rumpled napkin. Omit `--check` to record the transfer. The desktop checks also repeat the approach with the napkin moved out of reach. Use `reset(seed=3, options={"cloth": True})` with the detailed Apartment or VisionApartment to enable the same scene. Step info reports estimated load in newtons, peak clearance of the lowest node and horizontal centroid travel in meters.

Each scripted approach starts with the same 35 g napkin placed within reach. A single friction-limited constraint engages when both closing jaws touch the same patch of a fabric triangle. The jaws must apply positive pressure. The grip spreads from the triangle along the fabric using distances measured on the unfolded pattern. A nearby fold can touch the jaws without becoming attached to the grip. The SO-101 script samples the simulated height at the centre of the settled napkin to adjust its approach. This demonstration uses simulator state, without camera estimation. The SO-101 uses its fingertip spheres and PiPER uses its opposing pad boxes. Load feedback sums the reaction impulses from the grip and jaw contacts over each simulation step. Absorbed water changes the mass of individual particles. Gravity enters through the motion of the cloth and is counted once. Opening or overloading the grip releases the napkin. PiPER uses simulated cloth-mode servo gains of 850 N/m and 14 N·s/m within the existing force limits. A normal reset restores the original gains. These settings have no physical calibration. Other cloth contacts are mostly one-way, with an estimated blanket load on the seat springs.

[Taku lift](docs/media/load/final/taku-hold.png) · [SO-101 lift](docs/media/load/final/so101-hold.png) · [PiPER lift](docs/media/load/final/piper-hold.png) · [PiPER wrist](docs/media/load/final/piper-wrist.png)

Run `.venv/bin/python cloth_load_check.py` to suspend a dry napkin and one carrying 12 mL of water on one side. The check compares two grip locations against the expected 0.343 N and 0.461 N, raises a support to 10 cm below the grip and verifies unloading and release. This is a force balance check inside the simulation. It does not validate real fabric stiffness or friction.

Use `.venv/bin/python cloth_lift_view.py piper --record` to run the tidy transfer and save a force trace and three views. Substitute `so101` or `taku` for the other hands. Omit `--record` to reuse a saved frame. Replay restores joint positions and napkin geometry in a fresh scene, so other dynamic effects can differ.

The kitchen has 22 drawers on 44.5 cm slides and four upper doors with 1.54 radian hinge limits. The two upper drawer fronts under the basin are fixed. `joinery.py` defines the geometry, pulls, stops and tests. `run.py check` opens and closes the kitchen cabinets with a book in one drawer. The live renderer loads 4K color maps and 2K OpenGL normal and roughness maps for denim, walnut and parquet from assets/scans. Use `.venv/bin/python scans.py` to restore missing maps.

## Furniture physics

[Watch the cushion test](docs/media/Cushions.mp4) or open view 2 and hold Option while clicking a seat. In an orbit view, selecting a movable object switches to manual physics and holds the robot actuator commands. Release to let gravity take over. Press R to restore the initial layout. Press C for a repeatable drop. The ball normally sits in the basket. The demo starts it 29.5 cm above the seat, lifts it with an external force and releases it again.

[Sofa](docs/media/upholstery/after-wide.png) · [Seat piping](docs/media/upholstery/after-seat.png) · [Backrest](docs/media/upholstery/after-back.png) · [Impact and rebound](docs/media/Upholstery.mp4) · [Taku’s head and wrist views](docs/media/Taku-Views.png)

[Brush across a seat at half speed](docs/media/Brushed-seat.mp4) · [Loaded](docs/media/recovery/65.png) · [After lifting the ball](docs/media/recovery/135.png) · [Faded impression](docs/media/recovery/faded.png)

Hold Option and drag across one cushion or backrest. The viewer distributes a 40 N load across up to four springs under the pointer. Dragging off the selected panel unloads it. In the detailed simulation, each cell has a 440 N/m spring and two parallel Maxwell elements with initial stiffnesses of 61 and 14 N/m. The extra stress relaxes over 0.145 and 1.35 seconds. MuJoCo applies the instantaneous stiffness at each substep. Apartment updates the relaxation forces every 20 ms. The history lives outside the MuJoCo state, alongside the cloth and water. Tidy and staged resets clear it. Slight and busy resets initialize both branches at the settled displacement and give the pile two seconds of contact pressure before the first observation. A raw MuJoCo step alone omits relaxation.

Each of the six covers stores a pressure map. MuJoCo contact loads, the approximate supported blanket weight and the pointer press flatten the fabric pile. The effect on shading depends on the viewing angle and fades with a 15-second time constant. This map has no effect on friction. The time constants, pressure response and spring values are estimates.

Run `.venv/bin/python recovery_check.py` to check stress relaxation at fixed compression, reset, a ball drop and the shading difference at identical poses. The faded image advances material time by 15 seconds with the bodies held fixed. Run `.venv/bin/python brush_check.py` for the drag test, video and a backrest comparison [under load](docs/media/recovery/back-22.png) and [half a second after release](docs/media/recovery/back-47.png). The viewer applies an external force in that test.

The live sofa has six individually shaped upholstery meshes. Each has a rounded cord between two stitch channels, tucks near the corners and slight variation in the direction of the fabric pile. Compression pushes the sides outward and moves the cord with the cover. The renderer fits the surface locally around the medicine ball between spring samples. These details affect visible shape and shadows. The physical contact model still uses spring cells.

Run `.venv/bin/python upholstery_check.py --movie` to verify that each cover is closed, check normal orientation and compare GPU vertex positions with the spring displacements and ball surface. Both drop tests measure recovery against the seat with the loose pillows settled in place.

Each of the three seat cushions and three backrests uses a 4 × 5 array of contact boxes. Damped springs resist displacement and fixed tendons couple adjacent cells. The seats move vertically and the backs move horizontally. Stiffness, damping, friction and masses are estimates. The live shaders read all 120 displacements for surface shape, normals and shadows, including in VisionApartment. The stock MuJoCo renderer and offline Blender presentation omit live textile deformation. Blender retains its original static kitchen.

The 95 free household props include a thermal receipt, 11 sealed tins, 11 loose metal caps, seven spare mugs, ten spare plates, two stools, a steel teaspoon, a walnut tray, five beverage cans, eight ceramic jars, eight fitted lids, a maple spoon, three pillows, a basket and ball, two tabletop books, eight cookbooks, two cups, five plates, two vases, the tabletop succulent, a bowl and three lemons. Contact shapes approximate each prop. The basket and bowl have open interiors. The live tea and moisture fields are separate from the MuJoCo state. The three larger pots stay fixed. The Taku Apartment observation contains 1287 MuJoCo positions and 1190 velocities plus four task values. The cupboard inventory appends 39 free joints. The receipt adds one free joint and eight hinges. The entry adds two hinges and a slide after the stools. Match old state arrays by joint name. Earlier raw arrays need the additional positions and velocities before a full state restore. Textile vertex positions and previous positions live separately in env.fabrics.items. Read the cube through `d.joint("object_pose")`. The camera wrapper still exposes just the robot encoders and RGB.

Run `.venv/bin/python run.py check` for contact, compression and recovery tests. Run `.venv/bin/python realtime.py --cushions` to record both drops at 25 fps with ffmpeg and check the first impact. The physical parameters live in `furnishing.py`. Keep the grid layout in sync with `shaders/surface.vert` and the picking coordinates in `realtime.py`.

## Onboard vision

[Watch the head and right wrist together](docs/media/Onboard.mp4). Keys 5–8 follow the actual Taku optical frames, including wrist roll. Return to 1–4 for orbit controls. The interactive and vision environments start with a fixed downward head pose. The scripted demo uses the cube position and inverse kinematics. No policy has been trained.

```python
from vision import VisionApartment

with VisionApartment() as env:
    obs, _ = env.reset(seed=3)
    head, wrist, joints = obs["head"], obs["wrist"], obs["joints"]
    hold = env.unwrapped.normalize(env.unwrapped.d.ctrl)
    obs, reward, done, truncated, info = env.step(hold)
```

For Taku, VisionApartment returns two synchronized 640 × 480 RGB arrays (uint8, top row first) and 33 joint positions followed by 33 velocities. The 31 normalized actuator commands and 50 Hz control interval are unchanged. The observations omit the free base pose, object state, tray goal and score. Keep diagnostic info separate from policy inputs. Plain Apartment still exposes privileged state and its render method uses the stock rasterizer.

The GPU samples the moving MuJoCo camera frames with their 60° vertical field of view. The head clips the first 5 cm to clear its cosmetic lens shell. The wrist clips 4 mm. The views retain daylight, indirect shading and shadows with cinematic focus blur and vignetting disabled. These are simulated pinhole cameras without physical sensor noise. The wrist sees the surroundings as the arm rises and turns toward the table during approach.

Run `.venv/bin/python vision.py` to verify a scripted rollout and save a 25 fps side-by-side video. A graphical session and ffmpeg are required for this preview.

## Local setup

Clone the private project with its pinned Taku model. For an existing clone, `sh setup.sh` also initializes the submodule if needed.

```sh
git clone --recurse-submodules https://github.com/caelinsutch/robot-simulation.git
cd robot-simulation
```

Tested on macOS 27.3.1, Apple M1 Max with 32 GPU cores and 32 GB memory, Python 3.12.10, MuJoCo 3.3.7. Run from this directory. Setup uses Git and the Python 3 on PATH. A C++17 compiler is required for the live cloth solver. On macOS the Xcode Command Line Tools provide c++. The first detailed launch builds outputs/textile.so locally.

```sh
mkdir -p outputs
sh setup.sh
.venv/bin/python run.py check
.venv/bin/python preview.py
.venv/bin/python realtime.py --check
.venv/bin/python realtime.py
```

The renderer requires a graphical session. Use `--width 1280` to reduce the internal resolution from 1920 × 1080. Use `--seconds 11` for a timed window test or `--movie` to encode the camera sequence with ffmpeg. The check renders four stills, exercises camera controls, times 120 synchronized offscreen draws and checks the placement.

For manual actuator controls, use `.venv/bin/mjpython run.py view` on macOS. Use `demo` for the same motion in MuJoCo's stock viewer. Linux uses the venv Python for both commands. The first launch downloads the [Taku description](https://github.com/dyna-robotics/dyna_robot_description/tree/1b36030524aedffa25f19126f51ee24f8b252d89/dyna_taku) into vendor. The revision check is in setup.sh.

## Rebuild the renders

The linked examples are saved in `docs/media/`. Generated files go into the ignored `outputs/` directory.

The supplied assets include the packed cloth mesh and live meshes. The rendering tools use a separate Python 3.11 installation for Blender's Python module. On this Mac the following commands use Metal. Omit GPU=1 for CPU rendering.

```sh
mkdir -p outputs/tour
uv venv --python 3.11 outputs/blender
uv pip install --python outputs/blender/bin/python bpy==4.3.0 'numpy<2'
.venv/bin/python record.py
PACK=1 WIDTH=1920 SPP=96 outputs/blender/bin/python render.py
GPU=1 VIEWS=4,2,6 WIDTH=1600 SPP=40 outputs/blender/bin/python render.py 384
GPU=1 TOUR=1 SPP=7 WIDTH=896 outputs/blender/bin/python render.py
ffmpeg -y -loglevel error -framerate 24 -i outputs/tour/%04d.png -c:v libx264 -pix_fmt yuv420p -crf 16 -movflags +faststart outputs/Habitat.mp4
```

The tour uses two moving cameras. The living room shot is followed by an excerpt of the actual simulated lift and transfer. Render indices are zero-based. The Blender timeline starts at one.

## Edit the environment

- `assets/live/*_finish.npz` supplies per-corner normals and ambient occlusion. After changing a robot mesh, install `embreex==4.4.0.post1` in the project environment and run `.venv/bin/python robot_finish.py`. Append a robot name to rebuild one model. Each bake samples 64 hemisphere directions per shaded vertex against the other surfaces of its rigid link, with a 38 mm range. The renderer verifies triangle indices and reads vertex positions from MuJoCo. On PiPER the last 35 mm of each visual finger blends toward the physical pad edge to remove a 4.968 mm overhang. The original STL and contact boxes are unchanged. Rebuild the filtered normals after changing this fit with `.venv/bin/python edge_finish.py piper`. Moving links cast live shadows.

- `apartment.xml` holds the apartment footprint, support surfaces, task objects and cameras. `assemble.py` merges these with the pinned Taku MJCF in a temporary file to preserve relative paths.
- `room.py` builds the first set of visual primitives. `record.py` uses this version to export the compiled robot meshes, apartment dimensions and world transforms from one successful seed 3 run.
- `render.py` builds the Cycles materials, lenses and lights. `interior.py` adds the upholstery, kitchen, small props, window view and soft furnishings. `outputs/blender/bin/python drape.py` regenerates the static throw by settling a cloth grid on a sofa proxy. Rebuild the packed scene after geometry changes.
- `skylight.py` defines sky samples and radiance for the live area light. Rebuild the diffuse field with `.venv/bin/python daylight.py` after radiance changes, then update the room reflections with `.venv/bin/python reflections.py`.
- `backsplash.py` defines the tile courses, wall contacts and linear lights. After editing run `.venv/bin/python backsplash.py`, then `.venv/bin/python daylight.py` and `.venv/bin/python reflections.py`.
- `bindings.py` supplies the shared book dimensions and generates the closed volumes during the room bake. Run `.venv/bin/python binding_art.py` to regenerate the included cover textures using macOS fonts, then `.venv/bin/python bindings.py` to regenerate the meshes.
- `timber.py` supplies the live table geometry and shared apron dimensions. After changing the boards, run `.venv/bin/python timber.py`, then `.venv/bin/python daylight.py` and `.venv/bin/python reflections.py`. The room bake also exports the table.
- `appliances.py` and `pantry.py` define the physical refrigerator, cans, jars, lids and spoon. The room bake calls its mesh exporter. After editing only these appliances, run `.venv/bin/python appliances.py`, then rebuild the daylight and reflection maps. Pre-appliance detailed state vectors have different dimensions. Robot actuator and camera observation shapes are unchanged.
- `outputs/blender/bin/python bake.py` converts the packed scene's static furnishings to `assets/live` meshes and PNGs for MuJoCo. This script uses macOS sips. Run `outputs/blender/bin/python sky.py` to rebuild the live exterior maps. This fetches the two 8K HDR sources into outputs/glazing on first use. The four packed day and sky arrays ship with the viewer. If the panorama changes, update the window emission coordinates and skyline estimate in sky.py and refresh the reflection maps. After changing the static geometry or materials, run `.venv/bin/python -m pip install embreex==4.4.0.post1` and `.venv/bin/python daylight.py` to regenerate assets/live/bounce.npy. Then run `.venv/bin/python reflections.py` on the Mac to capture assets/live/reflections.npy. Both precomputed files ship with the viewer. If you adjust the sun angle, match the direction in daylight.py, the projection in realtime.py and the light vector in shaders/surface.frag. Then run preview.py and inspect outputs/overview.png and outputs/task.png. The generated visual meshes have no contact masks. Large furnishings use simple collision shapes. The exporter also writes owners.json to associate visual meshes with the matching physics bodies. The bounce bake omits loose props. The basin has separate floor, wall, rim, drain and faucet colliders. Run `.venv/bin/python run.py check` to verify the drop into the recess.
- The live cube, tray, table and robot remain in MuJoCo. The cube is 50 mm across. The scripted controller uses fingertip IK and a raised waist target with gravity compensation. It operates through the original actuators. A strict win requires opposing fingertip contact at least 8 cm above the starting surface and 25 released, settled tray steps. The actual fingertip contacts are on nail and nail-tip geoms. No learned weights are used.
- `.venv/bin/python bench.py > outputs/final.jsonl` runs the 20 development starts. This is a regression check for the environment. The original handoff is retained in HANDOFF.md for background.

## Asset sources

Poly Haven CC0 assets include [herringbone parquet](https://polyhaven.com/a/herringbone_parquet), [walnut](https://polyhaven.com/a/american_walnut_veneer), [denim](https://polyhaven.com/a/denim_fabric), [Homecoming Center Rooftop](https://polyhaven.com/a/homecoming_center_rooftop), [rooftop night](https://polyhaven.com/a/rooftop_night), [throw pillows](https://polyhaven.com/a/throw_pillows_01), [plant 1](https://polyhaven.com/a/potted_plant_01), [plant 2](https://polyhaven.com/a/potted_plant_02), [plant 4](https://polyhaven.com/a/potted_plant_04), [vase](https://polyhaven.com/a/ceramic_vase_02), [basket](https://polyhaven.com/a/wicker_basket_01), [bowl](https://polyhaven.com/a/wooden_bowl_01) and [lemon](https://polyhaven.com/a/lemon). The model download helper is fetch.py.

Art Institute of Chicago open-access images include [Carpet](https://www.artic.edu/artworks/14840), [The Great Wave](https://www.artic.edu/artworks/24645), [The Bedroom](https://www.artic.edu/artworks/28560) and [A Sunday on La Grande Jatte](https://www.artic.edu/artworks/27992). The live rug uses a different [Carpet from the same collection](https://www.artic.edu/artworks/6761). Its 843 × 1818 image is fitted to the existing footprint, changing the aspect ratio. Wool tufts, binding and fringe are procedural. Robot assets retain their upstream license in vendor/dyna_taku/LICENSE.
