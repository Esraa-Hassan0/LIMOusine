#!/usr/bin/env python3
"""Cube detector: RGB-D camera -> colored cube positions in the map frame.

Publishes /limo_cup/cubes (std_msgs/String, JSON list of
{"id", "color", "x", "y"}). Cubes are tracked by nearest-neighbour association
so IDs stay stable; a cube not seen for `forget_after` s while its location is
in view is dropped (it was moved or transferred).

TODO: topic names depend on the LIMO sim camera plugin - check with
`rostopic list` and override via the params below.
"""
import json
import math

import cv2
import numpy as np
import rospy
import tf2_ros
import tf2_geometry_msgs  # noqa: F401  (registers PoseStamped transforms)
import yaml
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robot_cfg  # noqa: E402

# HSV ranges (OpenCV: H 0-179). TODO Tune against the simulator/real lighting.
HSV_RANGES = {
    "red": [((0, 120, 70), (8, 255, 255)), ((172, 120, 70), (179, 255, 255))],
    "yellow": [((20, 120, 100), (35, 255, 255))],
    "green": [((40, 80, 50), (80, 255, 255))],
    "blue": [((100, 120, 50), (130, 255, 255))],
}
MIN_AREA = 30  # px


class CubeDetector:
    def __init__(self):
        self.bridge = CvBridge()
        self.tf = tf2_ros.Buffer()
        tf2_ros.TransformListener(self.tf)
        self.cam = None
        self.depth = None
        self.tracks = {}   # id -> dict(color, x, y, last_seen)
        self.next_id = 0
        self.assoc_dist = rospy.get_param("~assoc_dist", 0.15)
        # REAL ROBOT: locate cubes by intersecting the pixel ray with the floor (no depth needed)
        self.ground = rospy.get_param("~ground_plane", False)
        self.plane_z = rospy.get_param("~plane_z", 0.02)      # cube centre height above floor (m)
        self.fx = rospy.get_param("~fx", 0.0)                 # >0 => use these instead of camera_info
        self.fy = rospy.get_param("~fy", 0.0)
        self.cx = rospy.get_param("~cx", 0.0)
        self.cy = rospy.get_param("~cy", 0.0)
        self.forget_after = rospy.get_param("~forget_after", 30.0)
        self.map_frame = rospy.get_param("~map_frame", robot_cfg.map_frame())
        with open(rospy.get_param("~config")) as f:
            arena_cfg = yaml.safe_load(f)
        self.own_side = robot_cfg.own_side(arena_cfg)
        self.wall_y = arena_cfg["arena"]["wall_y"]

        rospy.Subscriber(rospy.get_param("~info_topic", "limo/color/camera_info"),
                         CameraInfo, self._info_cb, queue_size=1)
        rospy.Subscriber(rospy.get_param("~depth_topic", "limo/depth/image_raw"),
                         Image, self._depth_cb, queue_size=1)
        rospy.Subscriber(rospy.get_param("~rgb_topic", "limo/color/image_raw"),
                         Image, self._rgb_cb, queue_size=1)
        self.pub = rospy.Publisher("limo_cup/cubes", String, queue_size=1, latch=True)

    def _info_cb(self, msg):
        self.cam = msg

    def _depth_cb(self, msg):
        self.depth = msg

    def _rgb_cb(self, msg):
        have_intr = self.fx > 0 and self.fy > 0
        if self.cam is None and not have_intr:
            return
        if self.depth is None and not self.ground:
            return
        bgr = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        depth = None
        if not self.ground:
            depth = self.bridge.imgmsg_to_cv2(self.depth, "passthrough").astype(np.float32)
            if self.depth.encoding == "16UC1":
                depth /= 1000.0
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        if have_intr:
            fx, fy, cx, cy = self.fx, self.fy, self.cx, self.cy
        else:
            fx, fy = self.cam.K[0], self.cam.K[4]
            cx, cy = self.cam.K[2], self.cam.K[5]
        now = rospy.Time.now().to_sec()

        for color, ranges in HSV_RANGES.items():
            mask = np.zeros(hsv.shape[:2], np.uint8)
            for lo, hi in ranges:
                mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                if cv2.contourArea(c) < MIN_AREA:
                    continue
                m = cv2.moments(c)
                u, v = int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])
                if self.ground:
                    pt = self._ground_point(msg.header, u, v, fx, fy, cx, cy)
                    if pt is not None:
                        self._update_track(color, pt[0], pt[1], now)
                    continue
                z = float(depth[v, u])
                if not math.isfinite(z) or z <= 0.05:
                    continue
                p = PoseStamped()
                p.header = msg.header
                p.pose.position.x = (u - cx) * z / fx
                p.pose.position.y = (v - cy) * z / fy
                p.pose.position.z = z
                p.pose.orientation.w = 1.0
                try:
                    pm = self.tf.transform(p, self.map_frame, rospy.Duration(0.2))
                except Exception:
                    # image stamp slightly newer than the latest tf: use the latest transform
                    # (the robot moves little in one frame time)
                    try:
                        p.header.stamp = rospy.Time(0)
                        pm = self.tf.transform(p, self.map_frame, rospy.Duration(0.2))
                    except Exception as e:  # tf not ready yet
                        rospy.logwarn_throttle(5, "tf failed: %s", e)
                        continue
                self._update_track(color, pm.pose.position.x, pm.pose.position.y, now)

        self.tracks = {k: t for k, t in self.tracks.items()
                       if now - t["last_seen"] < self.forget_after}
        self.pub.publish(String(json.dumps(
            [{"id": k, "color": t["color"], "x": t["x"], "y": t["y"]}
             for k, t in self.tracks.items()
             if (t["y"] - self.wall_y) * self.own_side > 0])))

    def _ground_point(self, header, u, v, fx, fy, cx, cy):
        """Pixel (u,v) -> point on the plane z=plane_z of the map frame (camera frame must be optical: z forward)."""
        from geometry_msgs.msg import PointStamped
        d = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
        pts = []
        for k in (0.0, 1.0):
            q = PointStamped()
            q.header.frame_id = header.frame_id
            q.header.stamp = rospy.Time(0)            # latest transform
            q.point.x, q.point.y, q.point.z = (d * k).tolist()
            try:
                r = self.tf.transform(q, self.map_frame, rospy.Duration(0.2))
            except Exception as e:
                rospy.logwarn_throttle(5, "tf failed: %s", e)
                return None
            pts.append(np.array([r.point.x, r.point.y, r.point.z]))
        o, ray = pts[0], pts[1] - pts[0]
        if ray[2] > -1e-3:                            # ray does not go down to the floor
            return None
        t = (self.plane_z - o[2]) / ray[2]
        if t <= 0:
            return None
        return o + t * ray

    def _update_track(self, color, x, y, now):
        best, best_d = None, self.assoc_dist
        for k, t in self.tracks.items():
            d = math.hypot(t["x"] - x, t["y"] - y)
            if t["color"] == color and d < best_d:
                best, best_d = k, d
        if best is None:
            best = "cube_%d" % self.next_id
            self.next_id += 1
            self.tracks[best] = {"color": color, "x": x, "y": y, "last_seen": now}
        else:  # low-pass filter the position
            t = self.tracks[best]
            t["x"], t["y"], t["last_seen"] = 0.7 * t["x"] + 0.3 * x, 0.7 * t["y"] + 0.3 * y, now


if __name__ == "__main__":
    rospy.init_node("cube_detector")
    CubeDetector()
    rospy.spin()
