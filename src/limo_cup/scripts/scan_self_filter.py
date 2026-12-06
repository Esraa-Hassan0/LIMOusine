#!/usr/bin/env python3
"""Remove the robot's OWN payload from the lidar scan.

Why: after PICK the grasped cube (and gripper) sit ~0.13 m in front of base_link, inside the
chassis outline and next to the lidar (x=0.105). The lidar sees them at 7-10 cm, so
  * the local costmap gets lethal cells INSIDE the footprint -> DWA rejects every trajectory,
  * gmapping paints a phantom obstacle that moves with the robot -> map/localisation degrade.
Any return whose end point lies inside the robot's own outline (+ a small margin) cannot be a real
obstacle, so those beams are set to +inf (costmaps treat inf as free/clearing, gmapping ignores it).
Everything beyond the margin (real walls, boxes, pillars) is passed through unchanged."""
import math

import numpy as np


def filter_ranges(ranges, angle_min, angle_inc, laser_x, x_min, x_max, y_half, range_min):
    """Return (new_ranges, n_removed). Box is in base_link: x_min..x_max, |y| <= y_half."""
    r = np.asarray(ranges, dtype=float)
    a = angle_min + np.arange(len(r)) * angle_inc
    ok = np.isfinite(r) & (r > range_min)
    x = laser_x + r * np.cos(a)
    y = r * np.sin(a)
    inside = ok & (x >= x_min) & (x <= x_max) & (np.abs(y) <= y_half)
    out = r.copy()
    out[inside] = np.inf
    return out, int(inside.sum())


def main():
    import rospy
    from sensor_msgs.msg import LaserScan
    rospy.init_node("scan_self_filter")
    p = rospy.get_param
    laser_x = p("~laser_x", 0.105)
    x_min, x_max = p("~x_min", 0.03), p("~x_max", 0.20)   # front edge of chassis is 0.16
    y_half = p("~y_half", 0.13)                             # chassis half-width 0.11
    pub = rospy.Publisher("limo_cup/scan_filtered", LaserScan, queue_size=1)
    st = {"n": 0}

    def cb(m):
        out, n = filter_ranges(m.ranges, m.angle_min, m.angle_increment, laser_x,
                               x_min, x_max, y_half, m.range_min)
        st["n"] += n
        m.ranges = [float(v) for v in out]
        if m.intensities:
            m.intensities = []
        pub.publish(m)

    rospy.Subscriber("limo/scan", LaserScan, cb, queue_size=1)
    rospy.loginfo("scan_self_filter: limo/scan -> limo_cup/scan_filtered, box x[%.2f,%.2f] |y|<=%.2f",
                  x_min, x_max, y_half)
    rospy.spin()


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        ang = np.radians(np.arange(-10, 11, 1.0))
        rng = np.full(len(ang), 1.0)
        rng[10] = 0.06                    # straight ahead of the lidar: x = 0.165 -> payload
        out, n = filter_ranges(rng, ang[0], ang[1] - ang[0], 0.105, 0.03, 0.20, 0.13, 0.05)
        assert n == 1 and np.isinf(out[10]) and np.isfinite(out[0]), (n, out)
        rng[10] = 0.40                    # real obstacle 0.5 m ahead of base_link: kept
        out, n = filter_ranges(rng, ang[0], ang[1] - ang[0], 0.105, 0.03, 0.20, 0.13, 0.05)
        assert n == 0 and out[10] == 0.40
        print("scan_self_filter ok")
    else:
        main()
