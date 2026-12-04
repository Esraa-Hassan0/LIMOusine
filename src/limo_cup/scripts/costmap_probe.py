#!/usr/bin/env python3
"""Print what move_base's LOCAL costmap contains around the robot, as ASCII art.

Use when DWA reports "failed to produce path": it shows whether lethal/inscribed
cells sit inside (or right in front of) the robot's footprint.

    python3 costmap_probe.py            # one snapshot
    python3 costmap_probe.py --watch    # refresh every 2 s

The picture is in the ROBOT frame: robot at the centre, its FRONT is the TOP of
the picture, its LEFT is the left of the picture. Each character is 5 cm.

  @  lethal/inscribed cell INSIDE the footprint  (robot believes it is colliding)
  #  lethal/inscribed cell outside the footprint
  +  high cost (>= 50)       .  low cost (1-49)       (space) free      ?  unknown
  F  footprint cell that is free      ^  robot front marker (robot centre is 'R')
"""
import math
import sys

DEFAULT_FOOTPRINT = [[-0.16, -0.12], [-0.16, 0.12], [0.16, 0.12], [0.16, -0.12]]


def parse_footprint(value, default=DEFAULT_FOOTPRINT):
    """move_base stores the footprint param as a STRING like "[[x, y], ...]" (a list when
    loaded straight from yaml). Accept both; fall back to `default` if it is unusable."""
    import ast
    try:
        if isinstance(value, str):
            value = ast.literal_eval(value)
        pts = [[float(p[0]), float(p[1])] for p in value]
        return pts if len(pts) >= 3 else list(default)
    except Exception:
        return list(default)


def point_in_polygon(x, y, poly):
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def robot_to_world(xr, yr, pose):
    px, py, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return px + c * xr - s * yr, py + s * xr + c * yr


def cell_at(grid, width, height, res, origin, x, y):
    """(value, (row, col)) of the costmap cell containing world (x, y); (None, None) outside."""
    col = int(math.floor((x - origin[0]) / res))
    row = int(math.floor((y - origin[1]) / res))
    if 0 <= col < width and 0 <= row < height:
        return grid[row * width + col], (row, col)
    return None, None


def render(grid, width, height, res, origin, pose, footprint, half=0.6, step=0.05):
    """Return (ascii_lines, stats). Rows go from robot front (top) to back."""
    n = int(round(half / step))
    lines, in_fp = [], 0
    lethal_in = {}      # (row, col) -> (xr, yr): DISTINCT costmap cells inside the footprint
    lethal_out = set()  # distinct costmap cells outside it
    for i in range(n, -n - 1, -1):          # xr from +half down to -half
        xr = i * step
        row = ""
        for j in range(n, -n - 1, -1):      # yr from +half (left) to -half (right)
            yr = j * step
            v, idx = cell_at(grid, width, height, res, origin, *robot_to_world(xr, yr, pose))
            inside = point_in_polygon(xr, yr, footprint)
            in_fp += inside
            if v is None:
                ch = "?"
            elif v < 0:
                ch = "?"
            elif v >= 99:
                ch = "@" if inside else "#"
                if inside:
                    lethal_in.setdefault(idx, (xr, yr))
                else:
                    lethal_out.add(idx)
            elif v >= 50:
                ch = "+"
            elif v > 0:
                ch = "."
            else:
                ch = "F" if inside else " "
            if i == 0 and j == 0:
                ch = "R"
            row += ch
        lines.append(row)
    stats = {"lethal_inside_footprint": len(lethal_in), "lethal_outside": len(lethal_out),
             "footprint_cells": in_fp, "inside_cells_xy": list(lethal_in.values())}
    return lines, stats


def describe(stats):
    k = stats["lethal_inside_footprint"]
    if k == 0:
        return "No lethal cell inside the footprint."
    xs = [p[0] for p in stats["inside_cells_xy"]]
    ys = [p[1] for p in stats["inside_cells_xy"]]
    return ("%d lethal cell(s) INSIDE the footprint; centroid %.2f m ahead, %.2f m to the left "
            "(x range %.2f..%.2f, y range %.2f..%.2f)" %
            (k, sum(xs) / k, sum(ys) / k, min(xs), max(xs), min(ys), max(ys)))


def main():
    import rospy
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import robot_cfg
    import tf2_ros
    from nav_msgs.msg import OccupancyGrid
    from tf.transformations import euler_from_quaternion

    rospy.init_node("costmap_probe", anonymous=True)
    topic = rospy.get_param("~topic", "move_base/local_costmap/costmap")
    footprint = parse_footprint(rospy.get_param("move_base/local_costmap/footprint",
                                                DEFAULT_FOOTPRINT))
    tfbuf = tf2_ros.Buffer()
    tf2_ros.TransformListener(tfbuf)
    watch = "--watch" in sys.argv

    while not rospy.is_shutdown():
        msg = rospy.wait_for_message(topic, OccupancyGrid, timeout=10.0)
        info = msg.info
        try:
            t = tfbuf.lookup_transform(msg.header.frame_id, robot_cfg.frame("base_link"), rospy.Time(0),
                                       rospy.Duration(2.0))
        except Exception as e:
            print("tf lookup failed: %s" % e)
            return
        q = t.transform.rotation
        yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])[2]
        pose = (t.transform.translation.x, t.transform.translation.y, yaw)
        lines, stats = render(msg.data, info.width, info.height, info.resolution,
                              (info.origin.position.x, info.origin.position.y), pose, footprint)
        print("\nlocal costmap in robot frame (front = top), robot at (%.2f, %.2f) heading %.0f deg"
              % (pose[0], pose[1], math.degrees(yaw)))
        print("+" + "-" * len(lines[0]) + "+")
        for ln in lines:
            print("|" + ln + "|")
        print("+" + "-" * len(lines[0]) + "+")
        print(describe(stats))
        print("footprint used: %s" % footprint)
        if not watch:
            break
        rospy.sleep(2.0)


if __name__ == "__main__":
    main()
