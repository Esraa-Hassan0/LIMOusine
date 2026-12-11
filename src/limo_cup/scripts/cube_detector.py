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
        self.assoc_dist = rospy.get_param("~assoc_dist", 0.18)
        self.forget_after = rospy.get_param("~forget_after", 30.0)
        self.in_view_forget = rospy.get_param("~in_view_forget", 2.0)
        self.map_frame = rospy.get_param("~map_frame", robot_cfg.map_frame())
        with open(rospy.get_param("~config")) as f:
            arena_cfg = yaml.safe_load(f)
        self.own_side = robot_cfg.own_side(arena_cfg)
        self.wall_y = arena_cfg["arena"]["wall_y"]
        self.cube_z = arena_cfg.get("cube_size", 0.03) / 2.0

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
        if self.cam is None or self.depth is None:
            return
        bgr = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        depth = self.bridge.imgmsg_to_cv2(self.depth, "passthrough").astype(np.float32)
        if self.depth.encoding == "16UC1":
            depth /= 1000.0
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        fx, fy = self.cam.K[0], self.cam.K[4]
        cx, cy = self.cam.K[2], self.cam.K[5]
        now = rospy.Time.now().to_sec()
        seen_ids = set()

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
                if not (0 <= v < depth.shape[0] and 0 <= u < depth.shape[1]):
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
                tid = self._update_track(color, pm.pose.position.x, pm.pose.position.y, now)
                seen_ids.add(tid)

        self._prune_tracks(seen_ids, depth, msg.header, fx, fy, cx, cy, now)
        self.pub.publish(String(json.dumps(
            [{"id": k, "color": t["color"], "x": t["x"], "y": t["y"]}
             for k, t in self.tracks.items()
             if (t["y"] - self.wall_y) * self.own_side > 0])))

    def _prune_tracks(self, seen_ids, depth, cam_hdr, fx, fy, cx, cy, now):
        h, w = depth.shape[:2]
        keep = {}
        for k, t in self.tracks.items():
            if now - t["last_seen"] >= self.forget_after:
                continue
            if k in seen_ids:
                t["in_view_since"] = None
                keep[k] = t
                continue
            in_view_clear = False
            try:
                pm = PoseStamped()
                pm.header.frame_id = self.map_frame
                pm.header.stamp = cam_hdr.stamp
                pm.pose.position.x, pm.pose.position.y, pm.pose.position.z = t["x"], t["y"], self.cube_z
                pm.pose.orientation.w = 1.0
                pc = self.tf.transform(pm, cam_hdr.frame_id, rospy.Duration(0.05))
                Z = pc.pose.position.z
                if 0.40 <= Z <= 2.8:
                    u = int(round(fx * pc.pose.position.x / Z + cx))
                    v = int(round(fy * pc.pose.position.y / Z + cy))
                    if 40 <= u < w - 40 and 40 <= v < h - 40:
                        d_meas = float(depth[v, u])
                        if math.isfinite(d_meas) and d_meas >= Z - 0.12:
                            in_view_clear = True
            except Exception:
                # TF unavailable at image stamp: keep track without starting the in-view timer.
                keep[k] = t
                continue
            if in_view_clear:
                if t.get("in_view_since") is None:
                    t["in_view_since"] = now
                if now - t["in_view_since"] >= self.in_view_forget:
                    continue
            else:
                t["in_view_since"] = None
            keep[k] = t
        self.tracks = keep

    def _update_track(self, color, x, y, now):
        best, best_d = None, self.assoc_dist
        for k, t in self.tracks.items():
            d = math.hypot(t["x"] - x, t["y"] - y)
            if t["color"] == color and d < best_d:
                best, best_d = k, d
        if best is None:
            best = "cube_%d" % self.next_id
            self.next_id += 1
            self.tracks[best] = {"color": color, "x": x, "y": y, "last_seen": now, "in_view_since": None}
        else:  # low-pass filter the position
            t = self.tracks[best]
            t["x"], t["y"], t["last_seen"] = 0.7 * t["x"] + 0.3 * x, 0.7 * t["y"] + 0.3 * y, now
            t["in_view_since"] = None
        return best


if __name__ == "__main__":
    rospy.init_node("cube_detector")
    CubeDetector()
    rospy.spin()
