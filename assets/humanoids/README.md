# Manufacturer models

The XML, meshes and maps in each manufacturer directory are upstream files. Habitat adapts them in memory in `humanoids.py` and `assemble.py`. The model works offline.

- [Astribot S1](https://github.com/Astribot-Dev/astribot_descriptions/tree/43ae343941ded1dfca12b4fa60ec1bbc43904a3c/astribot_s1) uses [Apache 2.0](astribot/LICENSE). This subset includes the MJCF directory and the mesh and texture assets referenced by the dynamic model. The S1 assets were checked against the upstream v3.0.0 manifest. The adapter resolves includes relative to the robot file, scopes defaults, omits global fluid viscosity, rotates the head camera about its optical axis, limits wheel speed commands to ±7 rad/s and adds convex housing contacts with the room. It retains the original wheel rollers, gripper tendons and actuator definitions.
