#!/usr/bin/env python3
"""Per-robot settings shared by every node, so the same code runs one robot or two.

robot.launch sets these as parameters in the robot's namespace (e.g. /r1/own_side). Nodes read
them with RELATIVE names, so a node started inside <group ns="r1"> gets r1's values and a node
started at the root (single-robot full.launch) gets the defaults below / config/arena.yaml.

  own_side      -1 => y<0 is ours, +1 => y>0 is ours  (default: arena.yaml own_side)
  frame_prefix  TF prefix of this robot's frames, e.g. "r1/"  (default: "")
  map_frame     SLAM map frame                               (default: "map")
  model_name    Gazebo model name of this robot              (default: "limo")
"""
import rospy


def own_side(arena_cfg):
    return int(rospy.get_param("own_side", arena_cfg["own_side"]))


def frame(name):
    """'base_link' -> 'r1/base_link' in namespace r1, 'base_link' at the root."""
    return rospy.get_param("frame_prefix", "") + name


def map_frame():
    return rospy.get_param("map_frame", "map")


def model_name():
    return rospy.get_param("model_name", "limo")
