#!/usr/bin/env python3
"""Run WHILE the robot is stalled:  rosrun limo_cup diag_blocked.py
Prints what is physically/virtually within 0.4 m of base_link, per source, in the ROBOT frame
(x ahead, y left), so you can see what marks the lethal cells in front of the footprint."""
import math, rospy, tf2_ros, json
from sensor_msgs.msg import LaserScan, PointCloud2
from sensor_msgs import point_cloud2
from tf2_geometry_msgs import do_transform_point
from geometry_msgs.msg import PointStamped

def near(pts):
    return sorted([(round(x,2), round(y,2)) for x, y in pts if 0.0 < x < 0.4 and abs(y) < 0.3])[:12]

rospy.init_node("diag_blocked")
buf = tf2_ros.Buffer(); tf2_ros.TransformListener(buf)
def to_base(frame, stamp_pts):
    out = []
    t = buf.lookup_transform("base_link", frame, rospy.Time(0), rospy.Duration(1.0))
    for (x, y, z) in stamp_pts:
        p = PointStamped(); p.point.x, p.point.y, p.point.z = x, y, z
        q = do_transform_point(p, t).point; out.append((q.x, q.y))
    return out
scan = rospy.wait_for_message("limo/scan", LaserScan, 5)
pts = [(r*math.cos(scan.angle_min+i*scan.angle_increment), r*math.sin(scan.angle_min+i*scan.angle_increment), 0)
       for i, r in enumerate(scan.ranges) if scan.range_min < r < 1.0]
print("LIDAR hits near robot (base_link x,y):", near(to_base(scan.header.frame_id, pts)))
for name in ("limo_cup/cube_obstacles", "limo_cup/virtual_wall"):
    m = rospy.wait_for_message(name, PointCloud2, 3)
    p = list(point_cloud2.read_points(m, field_names=("x","y","z"), skip_nans=True))
    print(name, "near robot:", near(to_base(m.header.frame_id, p)))
