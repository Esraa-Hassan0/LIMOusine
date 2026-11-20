# LIMO Cup: Cube Clash (ROS 1 Noetic)

Autonomous robot that maps the arena, navigates around obstacles, and lifts colored cubes over the central wall. Goal: lowest point total left in our own area.

## Dependencies (Ubuntu 20.04 + ROS Noetic)

```bash
sudo apt install ros-noetic-desktop-full ros-noetic-gmapping ros-noetic-navigation \
  ros-noetic-gazebo-ros-pkgs ros-noetic-cv-bridge ros-noetic-tf2-geometry-msgs python3-yaml
# AgileX LIMO packages (provides limo_description and the robot model):
cd ~/limo_cup_ws/src && git clone https://github.com/agilexrobotics/limo_ros.git
```

## Build

```bash
cd ~/limo_cup_ws && catkin_make && source devel/setup.bash
```

## Run

| Command | What it starts |
|---|---|
| `roslaunch limo_cup sim.launch` | Gazebo arena + LIMO |
| `roslaunch limo_cup navigation.launch` | gmapping SLAM + move_base |
| `roslaunch limo_cup mission.launch` | detector, arm, mission state machine |
| `roslaunch limo_cup full.launch` | all of the above |

Change arena layout: edit `config/arena.yaml`, then `python3 scripts/gen_world.py`.
Test the target-selection logic without ROS: `python3 scripts/cube_selector.py`.

## Architecture

```
Gazebo/LIMO ──/scan──> gmapping ──/map──> move_base (global + DWA local)
     │                                         ▲
     └─RGB-D─> cube_detector ─/limo_cup/cubes─> mission_fsm ──goals──┘
                                                   │
                                  /limo_cup/arm/{pick,transfer,stow}
                                                   ▼
                                             arm_controller
```

Mission loop: `SELECT → GOTO_CUBE → PICK → GOTO_WALL → TRANSFER → SELECT`, with `RECOVER` on any failure (penalize cube, stow arm, re-select) and `EXPLORE` when no cubes are known.

## Status and TODO

| Piece | Status | Suggested owner |
|---|---|---|
| Arena world generator, configs, launch files | done, untested in Gazebo | integration |
| gmapping + move_base | configured, needs tuning | SLAM / planning |
| Cube selection (value / distance / risk / failures) | done, unit-checked | planning |
| Cube detector (HSV + depth + tf) | first draft, topic names unverified | perception |
| Mission FSM | working skeleton | integration |
| Frontier exploration (`EXPLORE` state) | done (own side only), unit-checked | SLAM |
| Arm controller | **stub** (always succeeds) | manipulation |
| Virtual wall in costmap (lidar cannot see the 10 cm wall) | done, needs map-origin offset for real robot | planning |
| Obstacle extraction from map (FSM uses config obstacles now) | TODO | planning |
| Collision avoidance with the other robot's arm | TODO | planning |
| System design document | TODO | everyone |

## Assumptions to verify

- Arena size (4 m x 5 m total) is a guess in `config/arena.yaml`; use the real dimensions.
- `sim.launch` uses `limo_description/urdf/limo_four_diff.xacro`; check the name in your checkout.
- Camera/laser topic and frame names (`/camera/...`, `/scan`, `laser_link`) must match the LIMO sim.
- Cubes are 4 cm; use the real size.
- Cube transfer position currently assumes the arm reaches straight over the wall in front of the robot.
