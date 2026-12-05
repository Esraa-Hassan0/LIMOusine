# LIMO Cup: Cube Clash (ROS 1 Noetic)

An autonomous AgileX LIMO that maps a walled arena, avoids obstacles, finds coloured cubes and
moves them over the central wall. Score = cube points left on **our** side (red 5, blue 3,
green 2, yellow 1), so lower is better. Penalties: +7 hitting the other robot's arm, +3 per
obstacle hit. The robot must never cross the wall; cubes may appear during a run.

Status: the full loop (explore, detect, select, drive, pick, drive to the wall, transfer) runs in
simulation with a **LIMO Pro + myCobot 280 + parallel gripper** model (`urdf/limo_cobot.xacro`,
all dimensions in `config/arm.yaml`). The simulated arm lifts cubes over the wall; a Gazebo-only
grasp assist holds the cube once the fingers close. The real-arm backend (pymycobot) is written
but **untested**, and the arm dimensions marked ASSUMED in `config/arm.yaml` must be measured.

---

## 1. Quick start

Tested set-up: ROS 1 Noetic in Docker (`ros:noetic`, `--net=host`, X11), workspace `~/LIMOusine`.

```bash
# dependencies (inside the container)
apt update && apt install -y ros-noetic-desktop-full ros-noetic-gmapping ros-noetic-navigation \
  ros-noetic-gazebo-ros-pkgs ros-noetic-cv-bridge ros-noetic-tf2-geometry-msgs \
  ros-noetic-joint-state-publisher ros-noetic-robot-state-publisher ros-noetic-xacro \
  ros-noetic-ros-control ros-noetic-ros-controllers ros-noetic-gazebo-ros-control \
  python3-yaml python3-numpy
# limo_description is NOT needed any more: the robot model is urdf/limo_cobot.xacro

# build (the AgileX package limo_ros must be in the same src/ folder)
cd ~/LIMOusine && catkin_make && source devel/setup.bash
chmod +x src/limo_cup/scripts/*.py          # needed after extracting a tarball

# RViz / Gazebo in Docker without a GPU
export LIBGL_ALWAYS_SOFTWARE=1

# run everything
roslaunch limo_cup full.launch
# arm only (no SLAM / mission): one cube in front of the robot, pick -> dock at the wall -> transfer
roslaunch limo_cup arm_test.launch
# or, in separate terminals, in this order:
roslaunch limo_cup sim.launch
roslaunch limo_cup navigation.launch
roslaunch limo_cup mission.launch                       # real camera detector
roslaunch limo_cup mission.launch cube_source:=oracle   # SIMULATION ONLY: cubes from Gazebo truth
```

Launch arguments:

| Launch file | Argument | Default | Meaning |
|---|---|---|---|
| `navigation.launch` | `scan_topic` | `/limo/scan` | lidar topic for gmapping and the costmaps |
| `navigation.launch` | `fuse` | `true` | start `odom_fusion.py` |
| `navigation.launch` | `imu_topic` | empty = auto-find | IMU topic (this robot: `/limo/imu`) |
| `navigation.launch` | `odom_topic` | `/odom` | wheel odometry topic (**unverified**, check `rostopic list`) |
| `navigation.launch` | `fuse_tf` | `false` | also publish the fused pose as TF (see section 6) |
| `mission.launch` | `cube_source` | `camera` | `camera` = `cube_detector.py`, `oracle` = `sim_cube_oracle.py` |

### Two robots (adversarial match)

```bash
roslaunch limo_cup full_dual.launch                        # r1 owns y<0, r2 owns y>0
roslaunch limo_cup full_dual.launch cube_source:=oracle    # sim only: cubes from Gazebo truth
roslaunch limo_cup full_dual.launch x:=-1.0 y:=-0.6       # r1 start pose; r2 starts at the mirror
```

Or one layer per terminal, in this order (both robots in each):

```bash
roslaunch limo_cup sim_dual.launch                          # Gazebo + both robots spawned
roslaunch limo_cup navigation_dual.launch                   # SLAM + move_base for r1 and r2
roslaunch limo_cup mission_dual.launch                      # perception + arm + mission for r1 and r2
roslaunch limo_cup mission_dual.launch cube_source:=oracle  # sim only
```

Same code for both robots, nothing duplicated. `launch/robot.launch` holds one robot's whole
stack (navigation + mission) and is included once by `full.launch` and twice by `full_dual.launch`
(`robot_ns:=r1` / `r2`). Every node uses **relative** topic names, so inside `/r1` they become
`/r1/cmd_vel`, `/r1/map`, `/r1/move_base`, `/r1/limo_cup/cubes` ... with no remaps. Per-robot
settings are 4 params in the robot's namespace, read by `scripts/robot_cfg.py`:

| Param | r1 | r2 | single robot |
|---|---|---|---|
| `own_side` | -1 | 1 | not set, `arena.yaml` value |
| `frame_prefix` | `r1/` | `r2/` | empty |
| `model_name` (Gazebo) | `limo_r1` | `limo_r2` | `limo` |
| `map_frame` | `map` | `map` | `map` |

The xacro takes `robot_ns`, so each robot's Gazebo plugins publish `/r1/limo/scan`, `/r1/odom`,
`/r1/arm_ctrl/...` and TF frames `r1/odom`, `r1/base_link`, `r1/laser_link` ... Both gmapping
instances share the `map` frame (in simulation it equals the Gazebo world), so RViz with fixed
frame `map` shows both robots. With no namespace every name is the same as before.

Add a cube during a run (simulation): `rosrun limo_cup spawn_cube.py <red|blue|green|yellow> <x> <y>`;
remove one: `rosrun limo_cup spawn_cube.py --delete <name>`.

Change the arena: edit `config/arena.yaml`, then `python3 scripts/gen_world.py` (rewrites `worlds/arena.world`).

---

## 2. Flow of the files (read this first)

### 2.1 Which launch file starts what

```
full.launch
 ├─ sim.launch ............ worlds/arena.world (Gazebo) + LIMO robot (xacro from limo_ros)
 │                           + joint_state_publisher + robot_state_publisher, spawn at (0, -0.8)
 ├─ navigation.launch ..... slam_gmapping            (gmapping, package)
 │                          odom_fusion.py            (if fuse:=true)
 │                          virtual_wall.py           (reads config/arena.yaml)
 │                          move_base                 (reads costmap_common/global/local.yaml,
 │                                                     dwa_local_planner.yaml)
 └─ mission.launch ........ cube_detector.py  OR  sim_cube_oracle.py   (cube_source)
                            cube_layer.py
                            arm_controller.py
                            mission_fsm.py            (reads config/arena.yaml)
```

### 2.2 Which node talks to which (topics and services)

```
 Gazebo / LIMO
   │  /limo/scan (LaserScan)  ───────────────► slam_gmapping ──► /map ───────────────┐
   │  /odom + TF odom→base_link ─────────────► slam_gmapping (+ TF map→odom)          │
   │  /limo/imu ──┐                                                                   │
   │  /odom ──────┴──► odom_fusion.py ──► /limo_cup/odom_fused (optional TF)          │
   │                                                                                  │
   │  /limo/color/image_raw  ┐                                                        │
   │  /limo/depth/image_raw  ├──► cube_detector.py ──► /limo_cup/cubes (JSON String) ─┤
   │  /limo/color/camera_info┘     (sim_cube_oracle.py publishes the same topic       │
   │                                from Gazebo ground truth instead)                 │
   │                                                                                  ▼
   │   virtual_wall.py ──► /limo_cup/virtual_wall ──┐                          mission_fsm.py
   │   cube_layer.py   ──► /limo_cup/cube_obstacles ┤                            │  │  │
   │        ▲  (/limo_cup/cubes, /limo_cup/target_cube)                           │  │  │
   │        └────────────────────────────────────────── /limo_cup/target_cube ◄───┘  │  │
   │   /limo/scan ──────────────────────────────────┤                               │  │
   │                                                 ▼                               │  │
   │                                  move_base costmaps (global + local)            │  │
   │                                                 │                               │  │
   │                                  navfn + DWA ◄──┴── goals (action) ◄────────────┘  │
   │                                      │                                             │
   └──────────────── /cmd_vel ◄───────────┘          /limo_cup/arm/{pick,transfer,stow} │
                                                      (std_srvs/Trigger) ───► arm_controller.py ◄┘
```

In words:
1. **Sensing → map.** The lidar feeds gmapping, which publishes `/map` and the `map→odom` TF.
2. **Cube list.** `cube_detector.py` (or the oracle in simulation) publishes every known cube,
   in the `map` frame, on `/limo_cup/cubes`.
3. **Costmaps.** move_base builds its costmaps from three marking sources: the lidar,
   `virtual_wall.py` (the 10 cm wall is below the lidar plane, so it is injected as points) and
   `cube_layer.py` (every cube except the current target).
4. **Decisions.** `mission_fsm.py` reads `/map`, `/limo_cup/cubes` and the costmaps, picks the
   next job, sends goals to move_base and calls the arm services. It publishes its chosen cube
   on `/limo_cup/target_cube`, which `cube_layer.py` uses to keep the target free.
5. **Motion.** move_base (navfn global planner + DWA local planner) publishes `/cmd_vel`.

### 2.3 Mission state machine (`scripts/mission_fsm.py`)

```
            ┌──────────────────────────────────────────────────────────────┐
            ▼                                                              │
 SELECT ──cube known?──yes──► GOTO_CUBE ─► PICK ─► GOTO_WALL ─► TRANSFER ──┤
   │                             │ fail       │ fail   │ fail      │ fail   │
   no                            └────────────┴────────┴───────────┴──► RECOVER ─┘
   ▼                                          (penalise cube, stow arm)
 EXPLORE ─► frontier goal (own side only) ─► back to SELECT
   │  a cube appears while driving: stop and go to SELECT
   └─ nothing left: idle, watch for new cubes, look again every 60 s
```

- `SELECT` scores each cube on our side by value, distance, obstacle clearance (**obstacles come
  from the live SLAM map**, falling back to `arena.yaml` until a map exists) and past failures.
- `GOTO_*` goals use a stall watchdog: no progress for 8 s clears the costmaps once, then aborts.
- After a successful `TRANSFER` the cube is never selected again.
- The node never exits on a navigation failure; it clears its state and retries after 10 s.

### 2.4 Every file and what it does

**Launch files** (`launch/`)

| File | Role |
|---|---|
| `full.launch` | one robot: `sim.launch` + `robot.launch` |
| `full_dual.launch` | two robots: `sim_dual.launch` + `navigation_dual.launch` + `mission_dual.launch` |
| `sim_dual.launch` | Gazebo + `spawn_robot.launch` for `r1` and for `r2` at the mirror pose |
| `navigation_dual.launch` / `mission_dual.launch` | `robot.launch` for `r1` and `r2` with only the navigation / only the mission half (`run_nav`, `run_mission` args) |
| `robot.launch` | one robot's stack in its namespace: `navigation.launch` + `mission.launch` |
| `spawn_robot.launch` | spawns one robot (+ its controllers) in a namespace; used by `sim.launch` and `sim_dual.launch` |
| `sim.launch` | Gazebo arena, LIMO model, robot/joint state publishers |
| `navigation.launch` | gmapping, odom fusion, virtual wall, move_base |
| `mission.launch` | cube source, cube layer, arm controller, mission FSM |

**Config** (`config/`)

| File | Used by | Content |
|---|---|---|
| `arena.yaml` | `gen_world.py`, `virtual_wall.py`, `sim_cube_oracle.py`, `mission_fsm.py` | arena size, wall, cubes, obstacles, spawn, standoffs, retry count, goal cost limit |
| `costmap_common.yaml` | move_base (both costmaps) | footprint, ranges, inflation, observation sources (`laser_scan`, `virtual_wall`, `cube_layer`) |
| `costmap_global.yaml`, `costmap_local.yaml` | move_base | frames, sizes, update rates |
| `dwa_local_planner.yaml` | move_base | velocity and acceleration limits, goal tolerances, scoring weights |

**World** (`worlds/arena.world`): generated by `scripts/gen_world.py` from `arena.yaml`. Do not edit by hand.

**Scripts** (`scripts/`), in the order data flows through them

| File | Type | Role | Offline self-test |
|---|---|---|---|
| `gen_world.py` | tool | writes `worlds/arena.world` from `arena.yaml` | - |
| `odom_fusion.py` | node | wheel odometry + IMU gyro → `/limo_cup/odom_fused` (`YawFuser`) | `python3 scripts/odom_fusion.py --test` |
| `virtual_wall.py` | node | publishes the wall as points on `/limo_cup/virtual_wall` | - |
| `cube_detector.py` | node | RGB-D → HSV colour + depth + TF → `/limo_cup/cubes` | - |
| `sim_cube_oracle.py` | node (sim only) | same topic from Gazebo ground truth, cubes within 3 m | - |
| `spawn_cube.py` | tool (sim only) | add/remove a cube while Gazebo runs: `rosrun limo_cup spawn_cube.py red -1.0 -1.5` | `python3 scripts/spawn_cube.py --test` |
| `cube_layer.py` | node | non-target cubes → `/limo_cup/cube_obstacles` | `python3 scripts/cube_layer.py --test` |
| `map_obstacles.py` | library | occupied cells of `/map` → obstacle circles | `python3 scripts/map_obstacles.py` |
| `frontier.py` | library | frontier cells, clustering, choosing a frontier, snapping a goal to a free cell | `python3 scripts/frontier.py` |
| `cube_selector.py` | library | cube score and choice, wall transfer pose | `python3 scripts/cube_selector.py` |
| `nav_utils.py` | library | stall decision, angle wrap, free-circle test, robot-frame maths | `python3 scripts/nav_utils.py` |
| `costmap_probe.py` | tool + library | ASCII picture of the local costmap in the robot frame (used by the stall report) | run as a node |
| `arm_controller.py` | node | services `pick`, `transfer`, `stow`, `open`, `close`: fine-aligns to the cube, grasps, carries it over the wall, verifies the drop; backends `sim` and `mycobot` | `python3 test/test_arm_logic.py` |
| `arm_kinematics.py` | library | FK/IK of the arm, pick and transfer path planning | `python3 scripts/arm_kinematics.py` |
| `arm_demo.py` | tool | drives one pick + transfer for `arm_test.launch` | - |
| `mission_fsm.py` | node | the state machine above; imports the libraries | - |

Import chain: `mission_fsm.py` → `cube_selector`, `frontier`, `map_obstacles` (→ `frontier`),
`nav_utils`, `costmap_probe`. The libraries need only `numpy`, so the self-tests run without ROS.

**Package files:** `package.xml`, `CMakeLists.txt` (installs every script and the launch, worlds
and config folders). A new script must be added to the `catkin_install_python` list and be
executable (`chmod +x`), otherwise roslaunch reports "cannot locate node".

---

## 3. Key topics, services and frames

| Name | Type | Producer → consumer |
|---|---|---|
| `/limo/scan` | `LaserScan` | robot → gmapping, costmaps |
| `/limo/imu` | `Imu` | robot → `odom_fusion` |
| `/limo/color/*`, `/limo/depth/*` | `Image`, `CameraInfo` | robot → `cube_detector` |
| `/map` | `OccupancyGrid` | gmapping → `mission_fsm` |
| `/limo_cup/cubes` | `String` (JSON list of `{id, color, x, y}` in `map`) | detector or oracle → `mission_fsm`, `cube_layer` |
| `/limo_cup/target_cube` | `String` (cube id, empty = none) | `mission_fsm` → `cube_layer` |
| `/limo_cup/virtual_wall`, `/limo_cup/cube_obstacles` | `PointCloud2` | `virtual_wall`, `cube_layer` → costmaps |
| `/limo_cup/odom_fused` | `Odometry` | `odom_fusion` → (optional TF) |
| `/limo_cup/arm/{pick,transfer,stow}` | `std_srvs/Trigger` | `mission_fsm` → `arm_controller` |
| `/move_base` | action | `mission_fsm` → move_base |
| `/cmd_vel` | `Twist` | move_base (and `mission_fsm` for in-place turns) → robot |

Frames: `map` (gmapping), `odom`, `base_link`, `laser_link`, `depth_link`. In simulation the
`map` frame coincides with the Gazebo world frame, which `virtual_wall` and `map_obstacles`
assume (see section 6).

---

## 4. System design (summary)

- **SLAM / localisation:** gmapping (particle filter) on the lidar, bounded to ±5 m, updated every
  0.2 m / 0.2 rad of motion. Odometry comes from the drive plugin; `odom_fusion.py` improves its
  heading with the IMU gyro (bias learned while stationary, slow pull toward the wheel yaw while
  driving straight).
- **Dynamic map updates:** obstacles are re-extracted from every new `/map`; cubes are added to or
  removed from the costmaps as the detector's list changes; the wall is a fixed virtual layer.
- **Planner:** navfn global + DWA local. Rotation in place is done by the FSM when the goal is more
  than 60° off heading (DWA dithers on goals behind the robot with reversing disabled).
- **Exploration:** frontier cells on our side only, clustered; the nearest reachable one (with a
  free-space snap and a blacklist of visited ones) becomes the next goal.
- **Cube selection:** score from colour value, distance, clearance from obstacles and number of
  failures; only cubes on our side are considered.
- **Arm:** navigation stops at `cube_standoff` / `wall_standoff`; `arm_controller` then fine-aligns
  (cube 0.22 m from the shoulder, base 0.22 m from the wall line) before grasping or transferring.

---

## 5. Status

| Piece | Status | Owner (suggested) |
|---|---|---|
| Arena world generator, configs, launch files | working in Gazebo | integration |
| gmapping + move_base | working; occasional stalls close to obstacles | SLAM / planning |
| Virtual wall | working (needs map-origin offset on the real robot) | planning |
| Frontier exploration | working, own side only | SLAM |
| Obstacles from the live SLAM map | working in simulation | SLAM |
| Cubes as costmap obstacles | written; needs `chmod +x`, then verify in simulation | SLAM |
| Wheel odom + IMU fusion | written, offline-tested; not yet in the TF chain | SLAM |
| Cube detector | detects cubes in simulation; colour limits not tuned | perception |
| Cube selection | working | planning |
| Mission FSM | full cycle runs twice in simulation | integration |
| **Arm controller** | works in simulation (offline-tested); real arm backend untested | manipulation |
| LIMO Cobot simulation model | written, validated offline only (not yet run in Gazebo) | manipulation |
| Avoiding the other robot's arm | TODO | planning |
| Final system design document | TODO | everyone |

---

## 6. Assumptions and known issues

- **Arena size is a guess** (4 m × 5 m, `config/arena.yaml`). Replace with the real dimensions,
  then re-run `gen_world.py`. Cube size (4 cm) and obstacle sizes are guesses too.
- **Map frame = arena frame.** True in simulation. On the real robot gmapping's origin is the
  start pose: set `map_x`, `map_y`, `map_yaw` on `virtual_wall` and give `map_obstacles` the same
  offset, or start the robot at a known pose.
- **Odom fusion and TF.** Gazebo (or the robot driver) already publishes `odom→base_link`. Do not
  use `fuse_tf:=true` unless that transform is switched off (`publishOdomTF` in the Gazebo drive
  plugin, or the driver's TF option), or the two will fight and localisation will jump.
- **Wall transfer:** navigation stops outside the wall's inflated costmap area; the arm then
  creeps to its configured transfer distance.
- **Close to obstacles.** The planner can pass within a few centimetres of the pillar and box. A
  real touch costs 3 points. Wider margins (inflation settings) still need tuning.
- `sim_cube_oracle.py` and the Gazebo ground truth in the stall report use `gazebo_msgs` and exist
  only in simulation; do not rely on them on the real robot.
- In Docker, files created by the container are owned by root. Run
  `sudo chown -R $USER ~/LIMOusine/src/limo_cup` once if extracting a tarball fails.

## 7. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `Cannot locate node of type [x.py]` | script not executable or not installed | `chmod +x scripts/*.py`, rebuild |
| RViz or Gazebo segfault | no GPU in Docker | `export LIBGL_ALWAYS_SOFTWARE=1`, kill leftover `gz` processes |
| `/scan` empty | lidar is `/limo/scan` | already the default; override `scan_topic` if different |
| Robot does not move | move_base not ready, or DWA rejecting all paths | read the `STALL REPORT` in the mission log |
| `/limo_cup/cubes` empty | detector sees nothing | check topics with `rostopic list`; use `cube_source:=oracle` to separate perception problems from navigation problems |
| Old behaviour after copying a new tarball | stale `devel/` or old files | re-extract, `catkin_make`, `source devel/setup.bash` |

## Regrip and cube choice

- **Failed catch**: `arm/pick` retries the grasp inside the service (`gripper.regrip_attempts`, default 2),
  re-aligning and re-planning from the latest cube position before each retry. Only when those are used
  up does it fail and the mission's RECOVER/failure counter takes over.
- **Dropped cube**: the arm checks the cube is still at the gripper whenever `arm/is_holding` is called and
  at the start of `arm/transfer`. The mission polls it (1 Hz) on the way to the wall; if the cube is lost it
  abandons the trip, counts a failure and re-selects (the cube is on the floor in view again). In simulation
  trigger it with `rosservice call /r1/limo_cup/arm/drop` while the robot is carrying a cube.
  The real-arm backend has no sensor yet and always reports "held".
- **Colour priority**: score = points / (1 + `cube_dist_weight` * distance), default 0.15 (`config/arena.yaml`).
  A far red now beats a near blue/green/yellow; between cubes of the same colour the nearer one still wins.
  `0` = strictly highest colour first, `1` = the previous behaviour.
