#!/usr/bin/env python3
"""Cube detector: RGB-D camera -> colored cube positions in the map frame.

Publishes /limo_cup/cubes (std_msgs/String, JSON list of
{"id", "color", "x", "y"}). Cubes are tracked persistently across the match by
1-to-1 nearest-neighbour association so IDs stay stable even when out of view;
confirmed tracks are forgotten only on explicit transfer notification or after
multiple consecutive unobstructed frames in clear view show empty space.

TODO: topic names depend on the LIMO sim camera plugin - check with
`rostopic list` and override via the params below.
"""
import json
import math
import os
import sys
import threading

import cv2
import numpy as np

try:
    import rospy
    import tf2_ros
    import yaml
    from cv_bridge import CvBridge
    from sensor_msgs.msg import CameraInfo, Image
    from std_msgs.msg import String

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import robot_cfg  # noqa: E402
except ImportError:  # allows running offline `--test` without ROS packages
    rospy = None

# HSV ranges (OpenCV: H 0-179). TODO Tune against the simulator/real lighting.
HSV_RANGES = {
    "red": [((0, 120, 70), (8, 255, 255)), ((172, 120, 70), (179, 255, 255))],
    "yellow": [((20, 120, 100), (35, 255, 255))],
    "green": [((40, 80, 50), (80, 255, 255))],
    "blue": [((100, 120, 50), (130, 255, 255))],
}
BASE_MIN_AREA = 30  # px at 640 px image width
UNCONFIRMED_TTL = 1.5  # s before unconfirmed 1-frame noise expires
DEFAULT_CAM_HEIGHT = 0.18  # wheel_radius (0.045) + camera.z (0.135) in config/arm.yaml
FLOOR_Z_MIN = -0.08  # m above floor (allows pitch wobble & minor depth noise)
FLOOR_Z_MAX = 0.10   # m above floor (rejects lifted/held cubes and arm textures)


def is_floor_height(zm, cam_z, cam_height=DEFAULT_CAM_HEIGHT,
                    z_min=FLOOR_Z_MIN, z_max=FLOOR_Z_MAX):
    """Return True if a map-frame z coordinate lies at floor-cube height (not lifted in air)."""
    z_above_floor = zm - (cam_z - cam_height)
    return z_min <= z_above_floor <= z_max


def pose_to_mat(tx, ty, tz, qx, qy, qz, qw):
    """Build a 4x4 homogeneous rigid transform matrix from translation and quaternion."""
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm > 0.0:
        qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm
    else:
        qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
    T = np.eye(4, dtype=np.float64)
    T[0, 0] = 1.0 - 2.0 * (qy * qy + qz * qz)
    T[0, 1] = 2.0 * (qx * qy - qz * qw)
    T[0, 2] = 2.0 * (qx * qz + qy * qw)
    T[1, 0] = 2.0 * (qx * qy + qz * qw)
    T[1, 1] = 1.0 - 2.0 * (qx * qx + qz * qz)
    T[1, 2] = 2.0 * (qy * qz - qx * qw)
    T[2, 0] = 2.0 * (qx * qz - qy * qw)
    T[2, 1] = 2.0 * (qy * qz + qx * qw)
    T[2, 2] = 1.0 - 2.0 * (qx * qx + qy * qy)
    T[0, 3], T[1, 3], T[2, 3] = float(tx), float(ty), float(tz)
    return T


def invert_rt(T):
    """Return the inverse of a 4x4 rigid transform matrix."""
    inv = np.eye(4, dtype=np.float64)
    R_t = T[:3, :3].T
    inv[:3, :3] = R_t
    inv[:3, 3] = -R_t @ T[:3, 3]
    return inv


def transform_point(T, x, y, z):
    """Transform a 3D point (x, y, z) by a 4x4 rigid transform matrix."""
    p = T[:3, :3] @ np.array([x, y, z], dtype=np.float64) + T[:3, 3]
    return float(p[0]), float(p[1]), float(p[2])


def tf_motion(T_prev, T_cur):
    """Return (translation_delta_m, rotation_delta_rad) between two 4x4 camera poses."""
    if T_prev is None or T_cur is None:
        return 0.0, 0.0
    dpos = float(np.linalg.norm(T_cur[:3, 3] - T_prev[:3, 3]))
    dR = T_prev[:3, :3].T @ T_cur[:3, :3]
    cos_a = max(-1.0, min(1.0, (float(np.trace(dR)) - 1.0) * 0.5))
    return dpos, math.acos(cos_a)


def scaled_min_area(width, base_area=BASE_MIN_AREA, base_width=640):
    """Scale contour minimum area with image width while rejecting tiny noise specks."""
    return max(10, int(base_area * (width / float(base_width)) ** 2))


def contour_depth(contour, depth, img_shape=None, min_depth=0.05, max_depth=4.0):
    """Return (u, v, front_z) for a contour, resisting NaNs and deeper floor-edge bleed."""
    m = cv2.moments(contour)
    if m["m00"] <= 0.0:
        return None
    u_f = m["m10"] / m["m00"]
    v_f = m["m01"] / m["m00"]
    dh, dw = depth.shape[:2]
    ih, iw = img_shape[:2] if img_shape is not None else (dh, dw)
    x0, y0, bw, bh = cv2.boundingRect(contour)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(iw, x0 + bw), min(ih, y0 + bh)
    if x1 <= x0 or y1 <= y0:
        return None
    roi_mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.drawContours(roi_mask, [contour - [x0, y0]], -1, 255, -1)
    if (dh, dw) == (ih, iw):
        depth_roi = depth[y0:y1, x0:x1]
        dmask = roi_mask
    else:
        dx0 = max(0, int(math.floor(x0 * dw / float(iw))))
        dy0 = max(0, int(math.floor(y0 * dh / float(ih))))
        dx1 = min(dw, max(dx0 + 1, int(math.ceil(x1 * dw / float(iw)))))
        dy1 = min(dh, max(dy0 + 1, int(math.ceil(y1 * dh / float(ih)))))
        depth_roi = depth[dy0:dy1, dx0:dx1]
        dmask = cv2.resize(roi_mask, (dx1 - dx0, dy1 - dy0), interpolation=cv2.INTER_NEAREST)
    eroded = cv2.erode(dmask, np.ones((3, 3), np.uint8))
    inner_vals = depth_roi[eroded > 0]
    inner_valid = inner_vals[np.isfinite(inner_vals) & (inner_vals > min_depth) & (inner_vals < max_depth)]
    if inner_valid.size >= 3:
        valid = inner_valid
    else:
        vals = depth_roi[dmask > 0]
        valid = vals[np.isfinite(vals) & (vals > min_depth) & (vals < max_depth)]
    if valid.size == 0:
        return None
    return u_f, v_f, float(np.median(valid))


def track_in_clear_view(tx, ty, T_cam_map, fx, fy, cx, cy, width, height, depth,
                        z_cube=0.015, z_min=0.30, z_max=1.85, occ_tol=0.12):
    """Return True only if (tx, ty) projects cleanly inside FOV margins and is unoccluded."""
    if depth is None or width <= 0 or height <= 0 or fx <= 0.0 or fy <= 0.0:
        return False
    xc, yc, zc = transform_point(T_cam_map, tx, ty, z_cube)
    if not math.isfinite(zc) or zc < z_min or zc > z_max:
        return False
    u = xc * fx / zc + cx
    v = yc * fy / zc + cy
    margin = max(16, int(0.06 * min(width, height)))
    if u < margin or u >= width - margin or v < margin or v >= height - margin:
        return False
    dh, dw = depth.shape[:2]
    du = max(0, min(dw - 1, int(round(u * dw / float(width)))))
    dv = max(0, min(dh - 1, int(round(v * dh / float(height)))))
    patch = depth[max(0, dv - 2):min(dh, dv + 3), max(0, du - 2):min(dw, du + 3)]
    valid = patch[np.isfinite(patch) & (patch > 0.05)]
    if valid.size == 0:
        return False
    return float(np.median(valid)) >= zc - occ_tol


def _track_seq(tid):
    """Extract numeric suffix of `cube_N` for deterministic tie-breaking."""
    if tid.startswith("cube_") and tid[5:].isdigit():
        return (0, int(tid[5:]))
    return (1, 0)


def _merge_confirmed_duplicates(tracks, merge_dist, min_hits):
    """Merge duplicate same-color confirmed tracks closer than `merge_dist`."""
    confirmed = sorted(
        (tid for tid, t in tracks.items() if t.get("hits", 1) >= min_hits),
        key=lambda tid: (-tracks[tid].get("hits", 1), _track_seq(tid)),
    )
    dropped = set()
    for i, keep_id in enumerate(confirmed):
        if keep_id in dropped:
            continue
        kt = tracks[keep_id]
        for cand_id in confirmed[i + 1:]:
            if cand_id in dropped:
                continue
            ct = tracks[cand_id]
            if ct["color"] == kt["color"] and math.hypot(
                ct["x"] - kt["x"], ct["y"] - kt["y"]
            ) < merge_dist:
                dropped.add(cand_id)
                tracks.pop(cand_id, None)


def update_tracks(tracks, detections, next_id, now, assoc_dist=0.18, merge_dist=0.10,
                  T_cam_map=None, cam_info=None, depth=None, allow_forget=True,
                  min_hits=2, max_missed=8, forget_in_view_sec=3.0,
                  unconfirmed_ttl=UNCONFIRMED_TTL, z_cube=0.015):
    """Update persistent cube tracks with 1-to-1 matching, confirmation, merge, and gated pruning."""
    pairs = []
    for tid, t in tracks.items():
        for idx, det in enumerate(detections):
            color, dx, dy = det[0], det[1], det[2]
            if t["color"] != color:
                continue
            d = math.hypot(t["x"] - dx, t["y"] - dy)
            if d < assoc_dist:
                pairs.append((d, tid, idx))
    pairs.sort(key=lambda item: (item[0], _track_seq(item[1]), item[2]))

    matched_tracks = set()
    matched_dets = set()
    for _, tid, idx in pairs:
        if tid in matched_tracks or idx in matched_dets:
            continue
        matched_tracks.add(tid)
        matched_dets.add(idx)
        det = detections[idx]
        dx, dy = det[1], det[2]
        t = tracks[tid]
        t["x"] = 0.7 * t["x"] + 0.3 * dx
        t["y"] = 0.7 * t["y"] + 0.3 * dy
        t["last_seen"] = now
        t["hits"] = max(t.get("hits", 1) + 1, det[3] if len(det) > 3 else 1)
        t["first_missed"] = None
        t["missed_frames"] = 0

    for idx, det in enumerate(detections):
        if idx in matched_dets:
            continue
        color, dx, dy = det[0], det[1], det[2]
        init_hits = det[3] if len(det) > 3 else 1
        tid = "cube_%d" % next_id
        next_id += 1
        tracks[tid] = {
            "color": color,
            "x": dx,
            "y": dy,
            "last_seen": now,
            "hits": init_hits,
            "first_missed": None,
            "missed_frames": 0,
        }
        matched_tracks.add(tid)

    for tid in list(tracks.keys()):
        if tid in matched_tracks:
            continue
        t = tracks[tid]
        if t.get("hits", 1) < min_hits:
            if now - t["last_seen"] > unconfirmed_ttl:
                del tracks[tid]
            continue
        if not allow_forget or T_cam_map is None or cam_info is None or depth is None:
            continue
        fx, fy, cx, cy, width, height = cam_info
        if track_in_clear_view(t["x"], t["y"], T_cam_map, fx, fy, cx, cy, width, height, depth,
                               z_cube=z_cube):
            if t.get("first_missed") is None:
                t["first_missed"] = now
            t["missed_frames"] = t.get("missed_frames", 0) + 1
            if t["missed_frames"] >= max_missed and (now - t["first_missed"]) >= forget_in_view_sec:
                del tracks[tid]
        else:
            t["first_missed"] = None
            t["missed_frames"] = 0

    _merge_confirmed_duplicates(tracks, merge_dist, min_hits)
    return next_id


def purge_picked_track(tracks, cube_id, dup_radius=0.15):
    """Remove `cube_id` and any close same-color split/duplicate track around its last position."""
    removed = tracks.pop(cube_id, None)
    if removed is None:
        return []
    purged = [cube_id]
    rx, ry, rcolor = removed["x"], removed["y"], removed["color"]
    for tid in list(tracks.keys()):
        t = tracks[tid]
        if t["color"] == rcolor and math.hypot(t["x"] - rx, t["y"] - ry) <= dup_radius:
            tracks.pop(tid, None)
            purged.append(tid)
    return purged


class CubeDetector:
    """RGB-D color/depth tracker publishing persistent own-side cubes in map coordinates."""

    def __init__(self):
        self.bridge = CvBridge()
        self.tf = tf2_ros.Buffer()
        tf2_ros.TransformListener(self.tf)
        self.lock = threading.Lock()
        self.cam = None
        self.depth = None
        self.last_T_map_cam = None
        self.tracks = {}   # id -> dict(color, x, y, last_seen, hits, first_missed, missed_frames)
        self.next_id = 0
        self.assoc_dist = rospy.get_param("~assoc_dist", 0.18)
        self.merge_dist = rospy.get_param("~merge_dist", 0.10)
        self.min_hits = rospy.get_param("~min_hits", 2)
        self.max_missed_frames = rospy.get_param("~max_missed_frames", 8)
        self.forget_in_view_sec = rospy.get_param("~forget_in_view_sec", 3.0)
        self.cam_height = rospy.get_param("~cam_height", DEFAULT_CAM_HEIGHT)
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
        rospy.Subscriber("limo_cup/cube_picked", String,
                         self._transferred_cb, queue_size=10)
        rospy.Subscriber("limo_cup/cube_transferred", String,
                         self._transferred_cb, queue_size=10)
        self.pub = rospy.Publisher("limo_cup/cubes", String, queue_size=1, latch=True)

    def _info_cb(self, msg):
        self.cam = msg

    def _depth_cb(self, msg):
        self.depth = msg

    def _transferred_cb(self, msg):
        cube_id = msg.data.strip()
        if not cube_id:
            return
        with self.lock:
            purged = purge_picked_track(self.tracks, cube_id, dup_radius=0.15)
            payload = self._serialize_tracks()
        if purged:
            self.pub.publish(String(payload))

    def _serialize_tracks(self):
        return json.dumps([
            {"id": k, "color": t["color"], "x": t["x"], "y": t["y"]}
            for k, t in self.tracks.items()
            if t.get("hits", 1) >= self.min_hits
            and (t["y"] - self.wall_y) * self.own_side > 0
        ])

    def _lookup_map_cam(self, frame_id, stamp):
        try:
            tf_msg = self.tf.lookup_transform(
                self.map_frame, frame_id, stamp, rospy.Duration(0.2)
            )
        except Exception:
            try:
                tf_msg = self.tf.lookup_transform(
                    self.map_frame, frame_id, rospy.Time(0), rospy.Duration(0.2)
                )
            except Exception as e:
                rospy.logwarn_throttle(5, "tf failed: %s", e)
                return None
        tr = tf_msg.transform.translation
        q = tf_msg.transform.rotation
        return pose_to_mat(tr.x, tr.y, tr.z, q.x, q.y, q.z, q.w)

    def _rgb_cb(self, msg):
        depth_msg = self.depth
        cam_msg = self.cam
        if cam_msg is None or depth_msg is None:
            return
        T_map_cam = self._lookup_map_cam(msg.header.frame_id, msg.header.stamp)
        if T_map_cam is None:
            return
        bgr = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        depth = self.bridge.imgmsg_to_cv2(depth_msg, "passthrough").astype(np.float32)
        if depth_msg.encoding == "16UC1":
            depth /= 1000.0
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        ih, iw = hsv.shape[:2]
        fx, fy = cam_msg.K[0], cam_msg.K[4]
        cx, cy = cam_msg.K[2], cam_msg.K[5]
        if fx <= 0.0 or fy <= 0.0:
            return
        min_area = scaled_min_area(iw)
        now = rospy.Time.now().to_sec()

        rgb_t = msg.header.stamp.to_sec()
        dep_t = depth_msg.header.stamp.to_sec()
        dt_img = abs(rgb_t - dep_t) if (rgb_t > 0.0 and dep_t > 0.0) else 0.0
        depth_synced = dt_img <= 0.15
        dpos, drot = tf_motion(self.last_T_map_cam, T_map_cam)
        self.last_T_map_cam = T_map_cam
        allow_forget = depth_synced and dpos <= 0.12 and drot <= 0.15
        if dt_img > 0.08 and (dpos > 0.05 or drot > 0.06):
            return  # avoid projecting rotated RGB contours onto a stale depth frame

        cam_z = float(T_map_cam[2, 3])
        floor_z = cam_z - self.cam_height
        detections = []
        kernel = np.ones((3, 3), np.uint8)
        for color, ranges in HSV_RANGES.items():
            mask = np.zeros((ih, iw), np.uint8)
            for lo, hi in ranges:
                mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                area = cv2.contourArea(c)
                if area < min_area:
                    continue
                meas = contour_depth(c, depth, img_shape=(ih, iw))
                if meas is None:
                    continue
                u, v, z = meas
                xc = (u - cx) * z / fx
                yc = (v - cy) * z / fy
                xm, ym, zm = transform_point(T_map_cam, xc, yc, z)
                if not is_floor_height(zm, cam_z, self.cam_height):
                    continue  # reject lifted/held cubes and colored arm/robot parts
                detections.append((color, xm, ym))

        T_cam_map = invert_rt(T_map_cam)
        cam_info = (fx, fy, cx, cy, iw, ih)
        with self.lock:
            self.next_id = update_tracks(
                self.tracks,
                detections,
                self.next_id,
                now,
                assoc_dist=self.assoc_dist,
                merge_dist=self.merge_dist,
                T_cam_map=T_cam_map,
                cam_info=cam_info,
                depth=depth,
                allow_forget=allow_forget,
                min_hits=self.min_hits,
                max_missed=self.max_missed_frames,
                forget_in_view_sec=self.forget_in_view_sec,
                z_cube=floor_z + 0.015,
            )
            payload = self._serialize_tracks()
        self.pub.publish(String(payload))


def _run_tests():
    # Camera at origin looking +X_map (+Z_cam = +X_map, +X_cam = -Y_map, +Y_cam = -Z_map)
    T_map_cam = np.array([
        [0.0, 0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.25],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    T_cam_map = invert_rt(T_map_cam)
    cam_info = (300.0, 300.0, 160.0, 120.0, 320, 240)
    floor_depth = np.full((240, 320), 1.0, dtype=np.float32)

    # 1. Confirmation requires min_hits=2; single-frame noise never confirms and expires quickly.
    tracks, nid = {}, 0
    nid = update_tracks(tracks, [("red", 1.0, 0.0), ("blue", 1.0, 0.4)], nid, now=1.0,
                        T_cam_map=T_cam_map, cam_info=cam_info, depth=floor_depth)
    assert len(tracks) == 2 and all(t["hits"] == 1 for t in tracks.values())
    nid = update_tracks(tracks, [("red", 1.01, 0.0)], nid, now=2.6,
                        T_cam_map=T_cam_map, cam_info=cam_info, depth=floor_depth)
    assert len(tracks) == 1 and tracks["cube_0"]["hits"] == 2  # blue expired, red confirmed

    # 2. Persistent memory: cube out of FOV (behind camera at x=-1.0) stays tracked forever.
    tracks["cube_behind"] = {"color": "green", "x": -1.0, "y": 0.0, "last_seen": 2.0,
                             "hits": 3, "first_missed": None, "missed_frames": 0}
    for i in range(20):
        nid = update_tracks(tracks, [("red", 1.0, 0.0)], nid, now=10.0 + i * 5.0,
                            T_cam_map=T_cam_map, cam_info=cam_info, depth=floor_depth)
    assert "cube_behind" in tracks

    # 3. Occluded or too-close cubes are not forgotten even when geometrically in front.
    occ_depth = np.full((240, 320), 0.35, dtype=np.float32)
    tracks["cube_occ"] = {"color": "yellow", "x": 1.0, "y": 0.0, "last_seen": 1.0,
                          "hits": 3, "first_missed": None, "missed_frames": 0}
    for i in range(10):
        nid = update_tracks(tracks, [], nid, now=110.0 + i * 0.5,
                            T_cam_map=T_cam_map, cam_info=cam_info, depth=occ_depth)
    assert "cube_occ" in tracks

    tracks["cube_close"] = {"color": "yellow", "x": 0.25, "y": 0.0, "last_seen": 1.0,
                            "hits": 3, "first_missed": None, "missed_frames": 0}
    for i in range(10):
        nid = update_tracks(tracks, [], nid, now=120.0 + i * 0.5,
                            T_cam_map=T_cam_map, cam_info=cam_info, depth=floor_depth)
    assert "cube_close" in tracks

    # 4. In-view empty spot: requires BOTH >=8 frames AND >=3.0 s continuous clear observation (0.30..1.85 m).
    tracks = {
        "cube_gone": {"color": "red", "x": 1.0, "y": 0.0, "last_seen": 1.0,
                      "hits": 4, "first_missed": None, "missed_frames": 0},
        "cube_close_gone": {"color": "yellow", "x": 0.72, "y": 0.0, "last_seen": 1.0,
                            "hits": 4, "first_missed": None, "missed_frames": 0},
        "cube_far": {"color": "blue", "x": 2.0, "y": 0.0, "last_seen": 1.0,
                     "hits": 4, "first_missed": None, "missed_frames": 0},
    }
    far_depth = np.full((240, 320), 2.2, dtype=np.float32)
    for i in range(9):  # 9 frames over only 1.6 s -> keep all
        nid = update_tracks(tracks, [], nid, now=200.0 + i * 0.2,
                            T_cam_map=T_cam_map, cam_info=cam_info, depth=far_depth)
    assert "cube_gone" in tracks and "cube_close_gone" in tracks and "cube_far" in tracks
    # Brief camera turn pauses forgetting; must reach >=8 frames and >=3.0 s to drop in-range empty cubes.
    nid = update_tracks(tracks, [], nid, now=202.0, T_cam_map=T_cam_map,
                        cam_info=cam_info, depth=far_depth, allow_forget=False)
    assert "cube_gone" in tracks
    for i in range(8):
        nid = update_tracks(tracks, [], nid, now=210.0 + i * 0.5,
                            T_cam_map=T_cam_map, cam_info=cam_info, depth=far_depth)
    assert "cube_gone" not in tracks and "cube_close_gone" not in tracks and "cube_far" in tracks
    # Also verify z_min=0.30 allows clearing phantom track at 0.35 m when viewed from pitched camera.
    assert track_in_clear_view(0.35, 0.0, T_cam_map, 300.0, 300.0, 160.0, 120.0, 320, 240,
                               far_depth, z_cube=0.22) is True

    # 4b. Close large cube (init_hits=2) confirms immediately on frame 1.
    tracks = {}
    nid = update_tracks(tracks, [("green", 0.7, 0.0, 2)], nid, now=250.0)
    assert list(tracks.values())[0]["hits"] == 2

    # 5. 1-to-1 association keeps two close same-color cubes distinct (0.12 m apart).
    tracks = {
        "cube_0": {"color": "red", "x": 1.0, "y": 0.0, "last_seen": 1.0,
                   "hits": 5, "first_missed": None, "missed_frames": 0},
        "cube_1": {"color": "red", "x": 1.0, "y": 0.12, "last_seen": 1.0,
                   "hits": 5, "first_missed": None, "missed_frames": 0},
    }
    nid = update_tracks(tracks, [("red", 1.01, 0.11), ("red", 0.99, 0.01)], nid, now=300.0,
                        T_cam_map=T_cam_map, cam_info=cam_info, depth=floor_depth)
    assert tracks["cube_0"]["y"] < 0.05 and tracks["cube_1"]["y"] > 0.08

    # 6. Duplicate confirmed tracks closer than merge_dist keep higher-hit/older ID.
    tracks = {
        "cube_2": {"color": "blue", "x": 1.2, "y": -0.2, "last_seen": 10.0,
                   "hits": 8, "first_missed": None, "missed_frames": 0},
        "cube_9": {"color": "blue", "x": 1.24, "y": -0.21, "last_seen": 10.0,
                   "hits": 2, "first_missed": None, "missed_frames": 0},
    }
    nid = update_tracks(tracks, [], nid, now=301.0, allow_forget=False)
    assert list(tracks.keys()) == ["cube_2"]

    # 7. contour_depth resists NaNs and deeper floor bleed around perimeter; scaled_min_area adapts to 320w.
    assert scaled_min_area(320) == 10 and scaled_min_area(640) == 30
    dep = np.full((240, 320), 1.4, dtype=np.float32)  # deeper background floor
    dep[56:65, 96:105] = 0.95  # cube interior (outer perimeter row/col stays 1.4!)
    dep[59:62, 99:102] = np.nan  # NaN hole right at contour centroid
    cnt = np.array([[[95, 55]], [[105, 55]], [[105, 65]], [[95, 65]]], dtype=np.int32)
    res = contour_depth(cnt, dep)
    assert res is not None and abs(res[2] - 0.95) < 1e-4

    # 8. is_floor_height accepts floor cubes regardless of map base_link z (0 or 0.045)
    #    and rejects lifted/carried cubes and arm textures.
    assert is_floor_height(-0.030, cam_z=0.135) is True   # odom z=0: floor=-0.045, cube=-0.030
    assert is_floor_height(0.015, cam_z=0.180) is True    # odom z=0.045: floor=0.0, cube=+0.015
    assert is_floor_height(0.080, cam_z=0.135) is False   # lifted cube (~0.125 m above floor)
    assert is_floor_height(0.155, cam_z=0.135) is False   # stowed carried cube / arm texture

    # 9. purge_picked_track removes close same-color split tracks while keeping others.
    tracks = {
        "cube_1": {"color": "green", "x": 1.15, "y": -0.52, "hits": 5},
        "cube_2": {"color": "green", "x": 1.26, "y": -0.51, "hits": 3},
        "cube_3": {"color": "yellow", "x": 1.22, "y": -0.51, "hits": 4},
        "cube_4": {"color": "green", "x": 1.45, "y": -0.52, "hits": 4},
    }
    purged = purge_picked_track(tracks, "cube_1", dup_radius=0.15)
    assert set(purged) == {"cube_1", "cube_2"}, purged
    assert set(tracks.keys()) == {"cube_3", "cube_4"}, tracks

    print("cube_detector ok")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        _run_tests()
    else:
        rospy.init_node("cube_detector")
        CubeDetector()
        rospy.spin()
