# limo_cup — LIMO Cup: Cube Clash

ROS 1 Noetic package for our LIMO Cup entry. The robot maps its own half of
the arena, chooses the most valuable low-risk cube, drives to it, picks it up,
carries it to the central wall and lifts it over into the opponent's half. Any
failure triggers recovery and re-planning; when no cube is known it explores
its own side instead of waiting.

- **Cube values** (points left in a half): red 5, blue 3, green 2, yellow 1.
- **Penalties**: obstacle hit +3, hitting the other robot's arm +7.
- **Goal**: finish with fewer points left on our side than the opponent.
- A cube only counts as transferred when released and resting fully on the
  other side; a cube still held at timeout does not count.

See the workspace [README](../../README.md) for setup and the competition PDF
in [`docs/`](../../docs/) for the full rules.

---

## Quick start (simulation)

From the workspace root, after building and sourcing (`source devel/setup.bash`):

```bash
roslaunch limo_cup full.launch
```

Or start the stages separately:

```bash
roslaunch limo_cup sim.launch            # Gazebo arena + robot
roslaunch limo_cup navigation.launch     # gmapping + move_base + virtual wall
roslaunch limo_cup mission.launch        # detector + arm + mission FSM
```

Headless / custom spawn:

```bash
roslaunch limo_cup sim.launch gui:=false x:=0.0 y:=-0.8 yaw:=0.0
```

> **Camera topic note (read this first if no cubes appear):** the AgileX
> simulation publishes `/limo/color/image_raw`, `/limo/depth/image_raw` and
> `/limo/color/camera_info`, while `cube_detector.py` defaults to
> `/camera/color/...`. Run the detector manually with the sim topics:
>
> ```bash
> rosrun limo_cup cube_detector.py \
>   _rgb_topic:=/limo/color/image_raw \
>   _depth_topic:=/limo/depth/image_raw \
>   _info_topic:=/limo/color/camera_info
> ```
>
> or add the same three `<param>` lines to `launch/mission.launch`.

---

## Package layout

```
limo_cup/
├── CMakeLists.txt          catkin build/install rules
├── package.xml             dependencies
├── README.md               this file
├── launch/
│   ├── sim.launch          Gazebo world + spawn LIMO + robot_state_publisher
│   ├── navigation.launch   gmapping, virtual wall, move_base (global + DWA)
│   ├── mission.launch      cube_detector, arm_controller, mission_fsm
│   └── full.launch         includes all three
├── config/
│   ├── arena.yaml          arena geometry, cubes, obstacles, tuning
│   ├── costmap_common.yaml shared footprint/inflation/observation sources
│   ├── costmap_global.yaml global costmap (static map, map frame)
│   ├── costmap_local.yaml  local rolling costmap (odom frame)
│   └── dwa_local_planner.yaml  velocity/acceleration limits, tolerances
├── worlds/
│   └── arena.world         generated SDF — do not hand-edit
└── scripts/
    ├── gen_world.py        config/arena.yaml -> worlds/arena.world
    ├── cube_detector.py    RGB-D -> /limo_cup/cubes (JSON)
    ├── cube_selector.py    target scoring (pure Python)
    ├── frontier.py         own-side frontier exploration (pure numpy)
    ├── virtual_wall.py     publishes the low wall into the costmap
    ├── arm_controller.py   pick/transfer/stow services (STUB)
    └── mission_fsm.py      mission state machine and navigation
```

---

## Dependencies

Declared in `package.xml`; on Ubuntu 20.04 / ROS Noetic:

```bash
sudo apt install ros-noetic-desktop-full ros-noetic-gmapping \
  ros-noetic-navigation ros-noetic-gazebo-ros-pkgs \
  ros-noetic-cv-bridge ros-noetic-tf2-geometry-msgs \
  ros-noetic-joint-state-publisher python3-yaml
```

Build-time/run-time ROS dependencies: `rospy`, `std_msgs`, `std_srvs`,
`geometry_msgs`, `sensor_msgs`, `nav_msgs`, `move_base_msgs`, `actionlib`,
`tf2_ros`, `tf2_geometry_msgs`, `cv_bridge`; run-time tools: `gazebo_ros`,
`gmapping`, `amcl`, `map_server`, `move_base`, `dwa_local_planner`,
`limo_description`.

The LIMO driver and robot model come from the vendored
[`src/limo_ros`](../limo_ros/README.md) (AgileX upstream, one local patch: a
`robot_namespace` xacro argument used by `sim.launch`).

---

## Build

```bash
cd ~/LIMOusine          # catkin workspace root
catkin_make
source devel/setup.bash
```

Launch files, YAML and Python scripts are read at runtime, so only changes to
`CMakeLists.txt`/`package.xml` require a rebuild. To rebuild just this package:

```bash
catkin_make --pkg limo_cup
```

After adding a new script, make it executable and list it in
`catkin_install_python(...)` in `CMakeLists.txt`.

---

## Launch files

| File | Includes / starts | Useful arguments |
|---|---|---|
| `sim.launch` | `gazebo_ros/empty_world.launch` with `worlds/arena.world`, spawns `limo_description/urdf/limo_four_diff.xacro`, `joint_state_publisher`, `robot_state_publisher` | `world`, `robot_xacro`, `x`, `y`, `yaw`, `gui` |
| `navigation.launch` | `slam_gmapping`, `virtual_wall.py`, `move_base` with costmap and DWA configs | `scan_topic` (default `/limo/scan`), `cmd_vel_topic` (default `/cmd_vel`) |
| `mission.launch` | `cube_detector.py`, `arm_controller.py`, `mission_fsm.py` (config passed as `~config`) | — |
| `full.launch` | all of the above | — |

Examples:

```bash
# Different world or robot model
roslaunch limo_cup sim.launch world:=$(rospack find limo_cup)/worlds/arena.world \
                               robot_xacro:=$(rospack find limo_description)/urdf/limo_four_diff.xacro

# Real lidar / base topic names
roslaunch limo_cup navigation.launch scan_topic:=/scan cmd_vel_topic:=/cmd_vel
```

`sim.launch` passes `robot_namespace:=/` to xacro, which
`limo_four_diff.gazebo` needs for its drive and controller plugins; this is the
patch applied to the vendored `limo_ros`. The setup is single-robot (no ROS
namespace).

---

## Nodes, topics and services

```
Gazebo/LIMO ──/limo/scan──> gmapping ──/map──> move_base (global + DWA)
     │                                            ▲
     └─RGB-D─> cube_detector ─/limo_cup/cubes─> mission_fsm ──goals──┘
                                                   │
                                  /limo_cup/arm/{pick,transfer,stow}
                                                   ▼
                                             arm_controller
```

| Node | Subscribes | Publishes / serves | Key params |
|---|---|---|---|
| `cube_detector` | `<~rgb_topic>`, `<~depth_topic>`, `<~info_topic>` (defaults `/camera/color/image_raw`, `/camera/depth/image_raw`, `/camera/color/camera_info`) | `/limo_cup/cubes` (`std_msgs/String`, latched JSON list of `{id, color, x, y}` in `map`) | `~assoc_dist` (0.15 m), `~forget_after` (5 s), `~map_frame` (`map`) |
| `mission_fsm` | `/limo_cup/cubes`, `/map` | `move_base` action goals, `/move_base/make_plan`, arm services | `~config` (path to `arena.yaml`) |
| `arm_controller` | — | `/limo_cup/arm/pick`, `/limo_cup/arm/transfer`, `/limo_cup/arm/stow` (`std_srvs/Trigger`) | `~simulate_only` (true) |
| `virtual_wall` | — | `/limo_cup/virtual_wall` (`sensor_msgs/PointCloud2`, frame `map`) | `~config`, `~map_x`, `~map_y`, `~map_yaw`, `~rate` (5 Hz) |
| `slam_gmapping` | `/limo/scan` (remapped) | `/map`, TF `map -> odom` | set in `navigation.launch` |
| `move_base` | `/limo/scan`, `/limo_cup/virtual_wall`, `/map`, TF | `/cmd_vel`, costmaps, `/move_base/make_plan` | `config/*.yaml` |

Debugging:

```bash
rostopic list
rostopic hz /limo/scan
rostopic echo /limo_cup/cubes
rostopic echo /limo_cup/virtual_wall --noarr
rosservice call /limo_cup/arm/pick
rosrun tf view_frames
rosrun rviz rviz
```

---

## Mission state machine

`mission_fsm.py` runs this loop:

```
            +-------------------------------------------+
            v                                           |
EXPLORE -> SELECT -> GOTO_CUBE -> PICK -> GOTO_WALL -> TRANSFER -> SELECT
   ^          |           |          |         |           |
   |          |           +----------+---------+-----------+--> RECOVER
   |          |                                                     |
   +----------+------------------------ SELECT <---------------------+
```

| State | Behaviour |
|---|---|
| `SELECT` | Score all detected cubes on our side ([`cube_selector.py`](scripts/cube_selector.py)); if none, go to `EXPLORE`. |
| `EXPLORE` | Drive to the best reachable frontier on our side ([`frontier.py`](scripts/frontier.py)); abort early if a cube appears. When no frontiers remain, finish. |
| `GOTO_CUBE` | Navigate to `cube_standoff` (0.25 m) from the cube, facing it. Aborts if the detector loses the cube. |
| `PICK` | Call `/limo_cup/arm/pick`. |
| `GOTO_WALL` | Navigate to a transfer pose at the cube's `x`, `wall_standoff` (0.30 m) from the wall, facing it. |
| `TRANSFER` | Call `/limo_cup/arm/transfer`; on success log the cube and re-select. |
| `RECOVER` | Penalize the cube, call `/limo_cup/arm/stow`, cancel goals, re-select. A cube is blacklisted after `max_grasp_retries + 1` failures. |

Navigation details:

- Goals are `move_base_msgs/MoveBaseGoal` in the `map` frame.
- `goto()` polls with a 0.2 s timeout, aborts after 60 s (exploration: 40 s),
  and can stop early when the target cube disappears or a cube is spotted.
- Exploration goals count as reached within 0.3 m, because DWA dithers at tight
  tolerances; precise alignment happens at `GOTO_CUBE`.
- Frontiers are checked against `/move_base/make_plan` and blacklisted for
  0.4 m if unreachable.

---

## Target selection

`cube_selector.py` is pure Python (no ROS) and self-tests when run directly.

Candidates are cubes on our side of the wall (`(y - wall_y) * own_side > 0`)
that have not exceeded the failure limit. Each is scored by:

```
score = points(cube) / (1 + distance_to_robot)
        - 0.5 * 3 / (1 + distance) * max(0, 1 - clearance / 0.35)
score *= 0.7 ^ failures(cube_id)
```

- The first term favours high-value, nearby cubes.
- The risk term reduces the score when the cube is closer than 0.35 m to an
  obstacle (obstacles are approximated as circles from `arena.yaml` until
  map-based extraction is implemented).
- The failure multiplier makes repeatedly un-graspable cubes progressively less
  attractive.
- `wall_transfer_pose()` returns `(cube.x, wall_y + own_side * standoff, yaw
  facing the wall)`.

---

## Frontier exploration

`frontier.py` is pure numpy (no ROS) and self-tests when run directly.
A frontier is a free cell with an unknown 4-neighbour; frontiers are grouped
into 8-connected clusters of at least 5 cells. For each cluster the node
chooses the free cell nearest the cluster centroid and keeps only goals on our
side (with a 0.25 m wall margin). The winner maximises
`cluster_size * resolution / (1 + distance)`; blacklisted points within 0.4 m
are skipped. The FSM drops either the best goal or the whole batch, then either
keeps exploring or declares exploration finished.

---

## Virtual wall

The central wall is only ~10 cm tall, so the lidar scans over it and it never
appears in the SLAM map — `move_base` would plan straight through it.
`virtual_wall.py` publishes a line of points along the wall (2 cm spacing,
`z = 0.05`, extended 0.3 m past both ends) in the `map` frame. The costmap
subscribes to it as a marking-only `PointCloud2` obstacle source
(`virtual_wall` in `config/costmap_common.yaml`), so it stays lethal even as
laser clearing updates.

Assumption: in simulation the `map` frame matches the arena frame. On the real
robot gmapping places the map origin at the start pose, so pass the map origin
in arena coordinates:

```bash
rosrun limo_cup virtual_wall.py _config:=<path>/arena.yaml \
  _map_x:=0.0 _map_y:=0.0 _map_yaw:=0.0
```

---

## World generation

`arena.yaml` is the single source of truth for the arena. `gen_world.py` writes
the SDF and fills in physics values:

- arena half-width `half_width_x`, half-depth `depth_per_side`, wall at `wall_y`
  (`wall_height` 0.10 m, `wall_thickness` 0.03 m), outer boundaries 0.25 m high;
- static obstacles from `obstacles` (box or cylinder, with height);
- dynamic 4 cm cubes (`cube_size`, mass 0.02 kg, friction 1.0) from `cubes`;
- ODE physics, 1 ms step, `sun` and `ground_plane` models.

```bash
python3 scripts/gen_world.py
python3 scripts/gen_world.py config/arena.yaml worlds/arena.world
```

Re-run it after any geometry edit, then relaunch `sim.launch`. Keep
`robot_spawn` consistent with the `x`/`y`/`yaw` defaults in `sim.launch`
(0.0, -0.8, 0.0) and with the robot's real start pose.

---

## Configuration reference

### `config/arena.yaml`

| Key | Meaning |
|---|---|
| `arena.half_width_x`, `arena.depth_per_side` | Arena spans `x ∈ [-hx, hx]`, each half `|y| <= depth` |
| `arena.wall_y`, `wall_height`, `wall_thickness` | Central wall placement and size |
| `own_side` | `-1` means `y < 0` is ours, `+1` means `y > 0` |
| `cube_size`, `cube_points` | Cube edge length and per-color values |
| `cubes` | `name`, `x`, `y`, `color` for each cube |
| `obstacles` | `name`, `shape` (`box`/`cylinder`), `x`, `y`, `size`, `height` |
| `robot_spawn` | Spawn pose in the arena frame |
| `wall_standoff` | Chassis distance to the wall for a transfer |
| `cube_standoff` | Chassis distance to a cube for the arm |
| `inflation_penalty_dist` | Clearance below which a cube is "risky" |
| `max_grasp_retries` | Failures allowed before a cube is skipped |

### Costmaps and planner

| File | What to tune |
|---|---|
| `costmap_common.yaml` | `footprint`, `inflation_radius`, `cost_scaling_factor`, sensor ranges and sources |
| `costmap_global.yaml` | Global frame/update rates (static map, not rolling) |
| `costmap_local.yaml` | Local rolling window size, resolution, rates |
| `dwa_local_planner.yaml` | `max_vel_x` (0.25), `max_vel_theta` (0.8), accelerations, `xy_goal_tolerance`, trajectory scoring weights |

Edit the YAML, relaunch `navigation.launch` (no rebuild needed). For quick
experiments without editing files:

```bash
rosparam set /move_base/DWAPlannerROS/max_vel_x 0.35
rosparam set /move_base/global_costmap/inflation_radius 0.4
```

GMapping tuning lives in `navigation.launch`: scan topic, particle count (30),
map resolution (0.03 m), update thresholds (0.2 m / 0.2 rad), and map bounds
(±5 m) sized for this small arena.

### Detector

HSV ranges and `MIN_AREA` are constants at the top of `cube_detector.py`; tune
them against the simulator/real lighting. Tracking parameters are ROS private
params (`~assoc_dist`, `~forget_after`, `~map_frame`). Topic names must match
your camera plugin (see the note at the top of this README).

---

## Testing

No ROS required:

```bash
python3 scripts/cube_selector.py   # target choice, own-side filter -> "selector ok -> r"
python3 scripts/frontier.py        # frontier detection, blacklist    -> "frontier ok -> ..."
```

In simulation, a healthy run looks like:

- `/limo/scan` at ~8 Hz and a growing `/map`;
- `/limo_cup/cubes` containing cubes once the camera topics are correct;
- `/limo_cup/virtual_wall` at 5 Hz;
- `mission_fsm` logging `state: SELECT/GOTO_CUBE/...` and `transferred cube_N`;
- `move_base` receiving goals and `/cmd_vel` moving the robot.

Suggested checks when something is wrong:

```bash
rostopic hz /limo/scan /map /limo_cup/cubes /limo_cup/virtual_wall
rosrun tf tf_echo map base_link
rosrun tf tf_echo map depth_link
rosservice call /limo_cup/arm/stow
```

---

## Running on the real robot

1. Do **not** launch `sim.launch`.
2. Start the AgileX base and lidar (requires the AgileX system image /
   `ydlidar_ros`; `limo_start.launch` defaults to `port_name:=ttyTHS1`):

   ```bash
   roslaunch limo_bringup limo_start.launch port_name:=ttyUSB0
   ```

3. Start SLAM/navigation and the mission, adapting the topic names:

   ```bash
   roslaunch limo_cup navigation.launch scan_topic:=/scan cmd_vel_topic:=/cmd_vel
   roslaunch limo_cup mission.launch
   ```

4. Set `virtual_wall`'s `map_x`/`map_y`/`map_yaw` to the map origin's pose in
   the arena (or always start the robot from a known pose, e.g. the configured
   `robot_spawn`).
5. Point the detector at the real camera topics and calibrate the HSV ranges.
6. Implement `arm_controller.py` for the real arm and return `success=False`
   on a failed grasp so `RECOVER` can react.

---

## Known limitations / TODO

| Piece | Status |
|---|---|
| Arena generator, configs, launch files | Done, untested end-to-end in Gazebo |
| gmapping + move_base | Configured, needs tuning |
| Cube selection (value/distance/risk/failures) | Done, self-tested |
| Cube detector (HSV + depth + TF) | First draft; sim topic names differ from defaults |
| Mission FSM | Working skeleton |
| Frontier exploration (own side) | Done, self-tested |
| Arm controller | **Stub** — always succeeds |
| Virtual wall in costmap | Done; map-origin offset needed on the real robot |
| Obstacle extraction from the map | TODO — risk term uses `arena.yaml` obstacles |
| Collision avoidance vs. the other robot's arm | TODO |
| Multi-robot / namespaced setup | Not supported |
| System design document | See `docs/` PDF (initial version) |

### Assumptions to verify

- Arena size (4 m × 5 m total), wall and object positions are guesses in
  `arena.yaml`; replace them with the real measurements and regenerate the world.
- `sim.launch` uses `limo_description/urdf/limo_four_diff.xacro`; confirm the
  model name in your checkout.
- Sim topics: `/limo/scan`, `/limo/color/image_raw`, `/limo/depth/image_raw`,
  `/limo/color/camera_info`; frames `laser_link`, `depth_link`, `base_link`.
- Cubes are 4 cm; use the real size.
- The transfer pose assumes the arm reaches straight over the wall in front of
  the chassis.
- `map` coincides with the arena frame only in simulation.
