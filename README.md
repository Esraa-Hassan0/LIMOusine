# LIMO Cup: Cube Clash — Team LIMOusine

ROS 1 Noetic workspace for LIMO Cup: an autonomous AgileX LIMO robot explores its
half of a walled 4 m × 5 m arena, maps it with SLAM, detects colored cubes,
picks them up with an arm and lifts them over the low central wall into the
opponent's half.

Each half is scored by the points of the cubes still inside it, so the goal is
the **lowest** total left on our side. Cube values: red 5, blue 3, green 2,
yellow 1. A transfer only counts if the cube is released and resting fully on
the other side before time runs out. Collisions with obstacles cost 3 points and
hitting the other robot's arm costs 7 points.

The full competition description is in
[`docs/LIMO Cup - Initial System Design Document.pdf`](docs/LIMO%20Cup%20-%20Initial%20System%20Design%20Document.pdf).

## Repository layout

```
LIMOusine/                        <- catkin workspace root
├── README.md                     <- this file: workspace setup and quick start
├── docs/
│   └── LIMO Cup - Initial System Design Document.pdf
└── src/
    ├── CMakeLists.txt            <- catkin toplevel.cmake
    ├── limo_cup/                 <- OUR package (all competition logic)
    │   ├── README.md             <- package details, nodes, topics, tuning
    │   ├── launch/               <- sim, navigation, mission, full
    │   ├── config/               <- arena, costmaps, DWA
    │   ├── worlds/arena.world    <- generated from config/arena.yaml
    │   └── scripts/              <- perception, FSM, planner helpers
    └── limo_ros/                 <- AgileX LIMO driver/description (vendored)
```

Only `limo_cup` is our code. `limo_ros` is the upstream AgileX stack, kept in
the workspace so the same checkout works on the simulator and the real robot
(it contains one local patch: a `robot_namespace` xacro argument).

## Requirements

- Ubuntu 20.04 with ROS Noetic (`ros-noetic-desktop-full`)
- Python 3 with `numpy`, `opencv`, `yaml` (installed with ROS + `python3-yaml`)
- For simulation: Gazebo from `desktop-full`

```bash
sudo apt update
sudo apt install ros-noetic-desktop-full ros-noetic-gmapping \
  ros-noetic-navigation ros-noetic-gazebo-ros-pkgs \
  ros-noetic-cv-bridge ros-noetic-tf2-geometry-msgs \
  ros-noetic-joint-state-publisher python3-yaml
```

No extra clone is needed: `limo_description`, `limo_base` and `limo_bringup`
are already in `src/limo_ros`.

## Build

The repository root **is** the catkin workspace:

```bash
cd ~/LIMOusine
catkin_make
source devel/setup.bash
```

Add the source line to `~/.bashrc` if you do not want to repeat it:

```bash
echo "source ~/LIMOusine/devel/setup.bash" >> ~/.bashrc
```

Rebuild only our package while iterating on launch/config files (Python scripts
and launch files do not need a rebuild at all):

```bash
catkin_make --pkg limo_cup
```

If `catkin_make` fails with permission errors, `build/` or `devel/` was created
by another user:

```bash
sudo rm -rf build devel
catkin_make
```

## Run

Everything (simulation + SLAM/navigation + mission):

```bash
roslaunch limo_cup full.launch
```

Start the pieces in separate terminals (easier to debug):

| Terminal | Command | Starts |
|---|---|---|
| 1 | `roslaunch limo_cup sim.launch` | Gazebo arena + LIMO |
| 2 | `roslaunch limo_cup navigation.launch` | gmapping SLAM + move_base |
| 3 | `roslaunch limo_cup mission.launch` | cube detector, arm stub, mission FSM |

Simulation without the Gazebo GUI (useful on a laptop/CI):

```bash
roslaunch limo_cup sim.launch gui:=false
```

Move the spawn pose:

```bash
roslaunch limo_cup sim.launch x:=0.0 y:=-0.8 yaw:=0.0
```

Inspect what is running:

```bash
rostopic list
rostopic echo /limo_cup/cubes
rostopic echo /limo_cup/virtual_wall --noarr
rosrun rviz rviz          # add Map, LaserScan, PointCloud2, TF displays
rostopic pub -1 /cmd_vel geometry_msgs/Twist '{linear: {x: 0.1}}'   # nudge test
```

Stop with `Ctrl-C` in each terminal (or `pkill -f roslaunch` if Gazebo hangs).

## Change the arena

The world is generated, not hand-edited:

1. Edit `src/limo_cup/config/arena.yaml` (dimensions, cube positions/colors,
   obstacles, spawn pose, standoffs).
2. Regenerate the Gazebo world:

   ```bash
   python3 src/limo_cup/scripts/gen_world.py
   ```

   Or with explicit paths:

   ```bash
   python3 src/limo_cup/scripts/gen_world.py \
     src/limo_cup/config/arena.yaml src/limo_cup/worlds/arena.world
   ```

3. Relaunch `sim.launch` (and restart `mission.launch`, which reads the same
   YAML at startup).

## Test the logic without ROS/Gazebo

The planner helpers are plain Python with no ROS imports:

```bash
python3 src/limo_cup/scripts/cube_selector.py   # -> "selector ok -> r"
python3 src/limo_cup/scripts/frontier.py        # -> "frontier ok -> first goal (...)"
```

These self-tests assert target selection, own-side filtering, frontier
detection and blacklisting, so run them after changing either module.

## Documentation

- [`src/limo_cup/README.md`](src/limo_cup/README.md) — package internals:
  nodes, topics, services, mission states, config keys, tuning and limitations.
- [`docs/`](docs/) — competition rules and initial system design (PDF).
- [`src/limo_ros/README.md`](src/limo_ros/README.md) — upstream AgileX LIMO
  driver and robot model.

## Current status (short version)

The full pipeline launches and the pure-Python planning logic is tested, but it
has not yet been validated end-to-end in Gazebo. Known gaps: the arm controller
is a stub, the cube detector topic names must be pointed at the LIMO camera,
and costmap/DWA parameters need tuning. See the limitations table and
assumptions in
[`src/limo_cup/README.md`](src/limo_cup/README.md#known-limitations--todo).

## Troubleshooting

| Symptom | Fix |
|---|---|
| `[launch] is not a launch file name` / package not found | `source devel/setup.bash` in that terminal |
| `[ERROR] [gazebo]: ... libgazebo_ros_skid_steer_drive.so` | `ros-noetic-gazebo-ros-pkgs` missing, or `src/limo_ros` not built |
| Gazebo opens with an empty world | `arena.world` not found — check `rospack find limo_cup` and regenerate the world |
| No `/scan` data | Lidar topic is `/limo/scan`; check `rostopic hz /limo/scan`, and pass `scan_topic:=...` if different |
| No cubes detected | Camera topics in the sim are `/limo/color/image_raw`, `/limo/depth/image_raw`, `/limo/color/camera_info`; see the detector note in the package README |
| `move_base` never gets a path / robot stuck at start | Check TF (`rosrun tf view_frames`), the map in RViz, and that gmapping has had a few seconds of `/scan` |
| Robot drives through the central wall | `virtual_wall` must be running; verify `/limo_cup/virtual_wall` is published and configured in `costmap_common.yaml` |
| `build/` owned by root | `sudo rm -rf build devel && catkin_make` |
