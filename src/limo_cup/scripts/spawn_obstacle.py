#!/usr/bin/env python3
"""SIMULATION ONLY: spawn or remove obstacles while Gazebo is running to test robot reaction.

Usage:
    rosrun limo_cup spawn_obstacle.py box -0.5 -1.2             # fixed box at (x, y)
    rosrun limo_cup spawn_obstacle.py cylinder 0.5 -1.0         # fixed cylinder at (x, y)
    rosrun limo_cup spawn_obstacle.py --delete dyn_obs_1        # remove an obstacle
    rosrun limo_cup spawn_obstacle.py --random                  # spawn 1 random obstacle on own side
    rosrun limo_cup spawn_obstacle.py --random --count 3 --interval 10 --ttl 20
    rosrun limo_cup spawn_obstacle.py --ahead 0.9               # spawn 0.9 m ahead of the robot
    python3 scripts/spawn_obstacle.py --test                    # run unit self-test (no ROS)
"""
import argparse
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_world import box, cyl, static_model  # noqa: E402

OBS_RGB = (0.85, 0.45, 0.1)   # bright orange-brown so dynamic obstacles stand out in Gazebo


def obstacle_sdf(name, x, y, shape="box", size=None, height=0.16):
    """Return <sdf> XML for a static obstacle resting on the floor (tall enough for lidar)."""
    if shape == "cylinder":
        r = size[0] if size else 0.05
        geom = cyl(r, height)
    else:
        sx, sy = (size[0], size[1]) if size and len(size) >= 2 else (0.14, 0.10)
        geom = box(sx, sy, height)
    model = static_model(name, x, y, height / 2.0, geom, OBS_RGB)
    return '<?xml version="1.0"?><sdf version="1.6">%s</sdf>' % model


def random_obstacle_xy(half_width_x=1.5, depth_per_side=1.5, own_side=-1, wall_y=0.0,
                       robot_xy=None, min_robot_dist=0.65, margin=0.45, rng=None):
    """Pick a random (x, y) on own_side, inside arena margins and away from the robot."""
    rng = rng or random
    y_lo = wall_y + margin if own_side > 0 else wall_y - depth_per_side + margin
    y_hi = wall_y + depth_per_side - margin if own_side > 0 else wall_y - margin
    for _ in range(100):
        x = rng.uniform(-half_width_x + margin, half_width_x - margin)
        y = rng.uniform(y_lo, y_hi)
        if robot_xy is None or math.hypot(x - robot_xy[0], y - robot_xy[1]) >= min_robot_dist:
            return round(x, 2), round(y, 2)
    return round(0.0, 2), round((y_lo + y_hi) / 2.0, 2)


def ahead_xy(robot_pose, dist=0.9):
    """World (x, y) `dist` metres straight ahead of robot_pose = (x, y, yaw)."""
    rx, ry, yaw = robot_pose
    return round(rx + dist * math.cos(yaw), 2), round(ry + dist * math.sin(yaw), 2)


def _get_robot_pose():
    import rospy
    from gazebo_msgs.srv import GetModelState
    from tf.transformations import euler_from_quaternion

    rospy.wait_for_service("/gazebo/get_model_state", timeout=5.0)
    r = rospy.ServiceProxy("/gazebo/get_model_state", GetModelState)("limo", "world")
    if not r.success:
        return None
    o = r.pose.orientation
    yaw = euler_from_quaternion([o.x, o.y, o.z, o.w])[2]
    return (r.pose.position.x, r.pose.position.y, yaw)


def _spawn(name, x, y, shape, size, height):
    import rospy
    from gazebo_msgs.srv import SpawnModel
    from geometry_msgs.msg import Pose

    rospy.wait_for_service("/gazebo/spawn_sdf_model")
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = x, y, height / 2.0
    pose.orientation.w = 1.0
    r = rospy.ServiceProxy("/gazebo/spawn_sdf_model", SpawnModel)(
        name, obstacle_sdf(name, x, y, shape, size, height), "", pose, "world")
    print("%s (%s at %.2f, %.2f): %s" % (name, shape, x, y, r.status_message))
    return r.success


def _delete(name):
    import rospy
    from gazebo_msgs.srv import DeleteModel

    rospy.wait_for_service("/gazebo/delete_model")
    r = rospy.ServiceProxy("/gazebo/delete_model", DeleteModel)(name)
    print("delete %s: %s" % (name, r.status_message))
    return r.success


def main(argv):
    parser = argparse.ArgumentParser(description="Spawn/delete dynamic test obstacles in Gazebo.")
    parser.add_argument("shape", nargs="?", choices=["box", "cylinder"], help="Obstacle shape")
    parser.add_argument("x", nargs="?", type=float, help="World X (m)")
    parser.add_argument("y", nargs="?", type=float, help="World Y (m)")
    parser.add_argument("name", nargs="?", help="Optional Gazebo model name")
    parser.add_argument("--delete", metavar="NAME", help="Delete an existing obstacle model")
    parser.add_argument("--random", action="store_true", help="Spawn random obstacle(s) on own side")
    parser.add_argument("--ahead", type=float, metavar="DIST",
                        help="Spawn obstacle DIST metres ahead of the robot")
    parser.add_argument("--count", type=int, default=1, help="Number of obstacles to spawn")
    parser.add_argument("--interval", type=float, default=8.0,
                        help="Seconds between spawns when --count > 1")
    parser.add_argument("--ttl", type=float, default=0.0,
                        help="Auto-delete spawned obstacles after TTL seconds (0 = keep)")
    parser.add_argument("--height", type=float, default=0.16, help="Obstacle height in metres")
    args = parser.parse_args(argv)

    import rospy
    rospy.init_node("spawn_obstacle", anonymous=True)

    if args.delete:
        return 0 if _delete(args.delete) else 1

    spawned = []
    if args.random or args.ahead is not None:
        for i in range(max(1, args.count)):
            if i > 0:
                rospy.sleep(args.interval)
            shape = args.shape or random.choice(["box", "cylinder"])
            pose = _get_robot_pose()
            if args.ahead is not None and pose is not None:
                x, y = ahead_xy(pose, args.ahead)
            else:
                rxy = (pose[0], pose[1]) if pose else None
                x, y = random_obstacle_xy(robot_xy=rxy)
            name = args.name or "dyn_obs_%d_%d" % (int(time.time()) % 10000, i)
            if _spawn(name, x, y, shape, None, args.height):
                spawned.append(name)
        if args.ttl > 0 and spawned:
            rospy.sleep(args.ttl)
            for name in spawned:
                _delete(name)
        return 0

    if args.shape is None or args.x is None or args.y is None:
        parser.print_help()
        return 2
    name = args.name or "dyn_obs_%d" % (int(time.time()) % 10000)
    return 0 if _spawn(name, args.x, args.y, args.shape, None, args.height) else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        s_box = obstacle_sdf("dyn_obs_1", -0.5, -1.2, "box")
        assert 'name="dyn_obs_1"' in s_box and "<box>" in s_box and "<static>true" in s_box
        s_cyl = obstacle_sdf("dyn_obs_2", 0.5, -1.0, "cylinder", size=[0.12], height=0.30)
        assert 'name="dyn_obs_2"' in s_cyl and "<cylinder>" in s_cyl and "<radius>0.12</radius>" in s_cyl
        rng = random.Random(42)
        for _ in range(20):
            x, y = random_obstacle_xy(robot_xy=(0.0, -0.65), min_robot_dist=0.55, rng=rng)
            assert -1.05 <= x <= 1.05 and -1.05 <= y <= -0.45
            assert math.hypot(x - 0.0, y + 0.65) >= 0.54
        ax, ay = ahead_xy((0.0, -0.8, 0.0), dist=1.0)
        assert abs(ax - 1.0) < 1e-6 and abs(ay + 0.8) < 1e-6
        print("spawn_obstacle ok")
    else:
        sys.exit(main(sys.argv[1:]))
