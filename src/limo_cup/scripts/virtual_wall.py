#!/usr/bin/env python3
"""Virtual wall: publishes a line of obstacle points along the central wall.

The real wall is only ~10 cm tall, so the lidar scans over it and it never
appears in the SLAM map. move_base would happily plan through it. This node
publishes the wall as a point cloud (frame `map`) that the costmap's
obstacle_layer marks as lethal (see config/costmap_common.yaml, source
`virtual_wall`, marking only - laser clearing cannot erase it because marking
is applied after clearing on every update).

Assumption: the `map` frame coincides with the arena frame of
config/arena.yaml. True in simulation (odom starts at the world origin). On the
real robot gmapping's map origin is the robot's START pose, so set
~map_x / ~map_y / ~map_yaw to where the map origin sits in the arena frame
(or equivalently start the robot at a known pose).
"""
import math


def wall_points(half_width, wall_y, spacing=0.02, z=0.05, margin=0.3,
                map_x=0.0, map_y=0.0, map_yaw=0.0):
    """Points (x, y, z) in the map frame along the wall, which in the arena
    frame runs from x=-half_width-margin to +half_width+margin at y=wall_y.
    (map_x, map_y, map_yaw) is the pose of the map frame in the arena frame."""
    n = int(round(2 * (half_width + margin) / spacing)) + 1
    c, s = math.cos(map_yaw), math.sin(map_yaw)
    pts = []
    for i in range(n):
        ax = -half_width - margin + i * spacing   # arena frame
        ay = wall_y
        dx, dy = ax - map_x, ay - map_y           # arena -> map (inverse pose)
        pts.append((c * dx + s * dy, -s * dx + c * dy, z))
    return pts


def main():
    import rospy
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import robot_cfg
    import yaml
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs import point_cloud2
    from std_msgs.msg import Header

    rospy.init_node("virtual_wall")
    with open(rospy.get_param("~config")) as f:
        arena = yaml.safe_load(f)["arena"]
    pts = wall_points(arena["half_width_x"], arena["wall_y"],
                      map_x=rospy.get_param("~map_x", 0.0),
                      map_y=rospy.get_param("~map_y", 0.0),
                      map_yaw=rospy.get_param("~map_yaw", 0.0))
    pub = rospy.Publisher("limo_cup/virtual_wall", PointCloud2, queue_size=1)
    rate = rospy.Rate(rospy.get_param("~rate", 5.0))
    rospy.loginfo("virtual wall: %d points along y=%.2f", len(pts), arena["wall_y"])
    while not rospy.is_shutdown():
        hdr = Header(stamp=rospy.Time.now(), frame_id=robot_cfg.map_frame())
        pub.publish(point_cloud2.create_cloud_xyz32(hdr, pts))
        rate.sleep()


if __name__ == "__main__":
    main()
