#!/usr/bin/env python3
"""SIMULATION-ONLY cube source: publishes cube positions straight from Gazebo.

This is NOT perception. It reads the cubes' true poses from the simulator and
publishes them in the same format as cube_detector.py (/limo_cup/cubes, JSON list of
{"id", "color", "x", "y"}), so the rest of the pipeline (selection, approach, wall
transfer, re-planning when cubes appear or move) can be tested before the camera
detector works. It cannot run on the real robot, and the final system must use
cube_detector.py. Enable with:  roslaunch limo_cup mission.launch cube_source:=oracle

Only cubes within ~range metres of the robot are reported, as a camera would see
them, and a cube deleted/moved in Gazebo disappears/moves here, which lets you test
"cubes added during a run": rosrun gazebo_ros spawn_model ... or Gazebo's insert tool
(new models need a colour: use scripts/spawn_cube.py, which names them cube_<colour>_<n>).
"""
import json
import re

import rospy
import yaml
from gazebo_msgs.srv import GetModelState, GetWorldProperties
from std_msgs.msg import String
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robot_cfg  # noqa: E402


def visible_cubes(cubes, robot_xy, max_range, own_side=None, wall_y=0.0):
    """Return nearby cubes on our side of the arena wall."""
    rx, ry = robot_xy
    return [c for c in cubes
            if (c["x"] - rx) ** 2 + (c["y"] - ry) ** 2 <= max_range ** 2
            and (own_side is None or (c["y"] - wall_y) * own_side > 0)]


SPAWNED = re.compile(r"^cube_(red|blue|green|yellow)_")


def color_of(name, configured):
    """Colour of a model: from arena.yaml, or from a spawn_cube.py name cube_<colour>_<n>."""
    if name in configured:
        return configured[name]
    m = SPAWNED.match(name)
    return m.group(1) if m else None


def main():
    rospy.init_node("sim_cube_oracle")
    with open(rospy.get_param("~config")) as f:
        cfg = yaml.safe_load(f)
    names = {c["name"]: c["color"] for c in cfg["cubes"]}
    own_side = robot_cfg.own_side(cfg)
    wall_y = cfg["arena"]["wall_y"]
    max_range = rospy.get_param("~range", 4.5)
    robot = rospy.get_param("~robot_model", robot_cfg.model_name())
    rospy.wait_for_service("/gazebo/get_model_state")
    get = rospy.ServiceProxy("/gazebo/get_model_state", GetModelState)
    rospy.wait_for_service("/gazebo/get_world_properties")
    world = rospy.ServiceProxy("/gazebo/get_world_properties", GetWorldProperties)
    pub = rospy.Publisher("limo_cup/cubes", String, queue_size=1, latch=True)
    rospy.logwarn("sim_cube_oracle: publishing cube positions from Gazebo ground truth "
                  "(simulation only, not perception)")
    rate = rospy.Rate(rospy.get_param("~rate", 5.0))
    while not rospy.is_shutdown():
        try:
            r = get(robot, "world")
            if r.success:
                cubes = []
                for name in world().model_names:       # includes cubes spawned during the run
                    color = color_of(name, names)
                    if color is None:
                        continue
                    s = get(name, "world")
                    if s.success and s.pose.position.z <= 0.08:
                        cubes.append({"id": name, "color": color,
                                      "x": s.pose.position.x, "y": s.pose.position.y})
                vis = visible_cubes(cubes, (r.pose.position.x, r.pose.position.y), max_range,
                                    own_side, wall_y)
                pub.publish(String(json.dumps(vis)))
        except rospy.ServiceException:
            pass
        rate.sleep()


if __name__ == "__main__":
    main()
