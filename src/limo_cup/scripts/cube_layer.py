#!/usr/bin/env python3
"""Cube layer: puts the cubes we are NOT going for into the costmaps.

A 4 cm cube is below the lidar plane, so the planner would drive straight over it - and a
bumped cube is a moved cube. This publishes every detected cube EXCEPT the current target as
obstacle points (PointCloud2, frame map) that the obstacle layer marks, so paths and the local
planner steer around them. The target stays free so the robot can approach it.
It follows /limo_cup/cubes, so cubes that appear, move or get picked up update the costmaps
within one cycle (dynamic map update); the marking source is republished at `rate` Hz.
"""
import json
import math


def cube_points(cubes, target_id, ring=0.004, z=0.05):
    """Obstacle points (x, y, z): a small ring of 4 points around each non-target cube, so the
    marked cell survives costmap resolution rounding."""
    pts = []
    for c in cubes:
        if c.get("id") == target_id:
            continue
        for k in range(4):
            a = k * math.pi / 2
            pts.append((c["x"] + ring * math.cos(a), c["y"] + ring * math.sin(a), z))
    return pts


def main():
    import rospy
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import robot_cfg
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs import point_cloud2
    from std_msgs.msg import Header, String

    rospy.init_node("cube_layer")
    st = {"cubes": [], "target": None, "n": -1}
    rospy.Subscriber("limo_cup/cubes", String, lambda m: st.update(cubes=json.loads(m.data)),
                     queue_size=1)
    rospy.Subscriber("limo_cup/target_cube", String, lambda m: st.update(target=m.data or None),
                     queue_size=1)
    pub = rospy.Publisher("limo_cup/cube_obstacles", PointCloud2, queue_size=1)
    rate = rospy.Rate(rospy.get_param("~rate", 4.0))
    while not rospy.is_shutdown():
        pts = cube_points(st["cubes"], st["target"])
        if len(pts) // 4 != st["n"]:
            st["n"] = len(pts) // 4
            rospy.loginfo("cube layer: %d cube(s) marked as obstacles (target %s kept free)",
                          st["n"], st["target"])
        hdr = Header(stamp=rospy.Time.now(), frame_id=robot_cfg.map_frame())
        pub.publish(point_cloud2.create_cloud_xyz32(hdr, pts))
        rate.sleep()


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        cs = [{"id": "a", "x": 1.0, "y": -1.0}, {"id": "b", "x": -0.5, "y": -0.2}]
        p = cube_points(cs, "a")
        assert len(p) == 4 and all(abs(x + 0.5) <= 0.016 and abs(y + 0.2) <= 0.016 for x, y, _ in p)
        assert len(cube_points(cs, None)) == 8 and cube_points([], None) == []
        print("cube_layer ok")
    else:
        main()
