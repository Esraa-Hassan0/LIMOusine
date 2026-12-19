"""Small pure-Python navigation helpers (no ROS), so they can be unit-tested."""
import math
import threading

import numpy as np


def stall_action(prev, cur, cleared, min_move=0.10, min_turn=0.35, allow_turn_only=True):
    """Decide what to do about a goal that may be stalled.

    prev, cur : (x, y, yaw) of the robot at the start / end of one check window.
    cleared   : True if the costmaps were already cleared during this goal.

    Returns "ok"    - the robot moved >= min_move m or (when allow_turn_only) turned >= min_turn rad.
            "clear" - no progress, first time: clear the costmaps (stale obstacle
                      cells under the robot can make DWA reject every trajectory).
            "abort" - no progress even after clearing: give up on the goal early.
    """
    moved = math.hypot(cur[0] - prev[0], cur[1] - prev[1])
    d = cur[2] - prev[2]
    turned = abs(math.atan2(math.sin(d), math.cos(d)))
    if moved >= min_move or (allow_turn_only and turned >= min_turn):
        return "ok"
    return "abort" if cleared else "clear"


def wrap_angle(a):
    """Wrap an angle to (-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


def clear_circle(cost, resolution, origin_xy, x, y, radius, thresh=99):
    """True if no costmap cell with value >= thresh (inscribed/lethal) lies within `radius`
    of (x, y): the robot can spin in place there. `cost` is a 2-D OccupancyGrid-valued array
    (0..100, -1 unknown). A robot outside the map counts as NOT clear."""
    ox, oy = origin_xy
    h, w = cost.shape
    c0, r0 = int((x - ox) / resolution), int((y - oy) / resolution)
    n = int(math.ceil(radius / resolution))
    r_lo, r_hi = max(0, r0 - n), min(h, r0 + n + 1)
    c_lo, c_hi = max(0, c0 - n), min(w, c0 + n + 1)
    if r_lo >= r_hi or c_lo >= c_hi:
        return False
    rr, cc = np.mgrid[r_lo:r_hi, c_lo:c_hi]
    d2 = (ox + (cc + 0.5) * resolution - x) ** 2 + (oy + (rr + 0.5) * resolution - y) ** 2
    blocked = (cost[r_lo:r_hi, c_lo:c_hi] >= thresh) & (d2 <= radius ** 2)
    return not blocked.any()


def nearest_blocked(cost, resolution, origin_xy, x, y, search=0.8, thresh=99):
    """Distance (m) from (x, y) to the nearest cell with value >= thresh within `search`,
    or None if there is none (or the point is outside the map)."""
    ox, oy = origin_xy
    h, w = cost.shape
    c0, r0 = int((x - ox) / resolution), int((y - oy) / resolution)
    n = int(math.ceil(search / resolution))
    r_lo, r_hi = max(0, r0 - n), min(h, r0 + n + 1)
    c_lo, c_hi = max(0, c0 - n), min(w, c0 + n + 1)
    if r_lo >= r_hi or c_lo >= c_hi:
        return None
    rr, cc = np.mgrid[r_lo:r_hi, c_lo:c_hi]
    d2 = (ox + (cc + 0.5) * resolution - x) ** 2 + (oy + (rr + 0.5) * resolution - y) ** 2
    hit = (cost[r_lo:r_hi, c_lo:c_hi] >= thresh) & (d2 <= search ** 2)
    return float(math.sqrt(d2[hit].min())) if hit.any() else None


def to_robot_frame(pose, x, y):
    """World point (x, y) -> (ahead, left) in metres relative to pose = (x, y, yaw)."""
    px, py, yaw = pose
    dx, dy = x - px, y - py
    c, s = math.cos(yaw), math.sin(yaw)
    return c * dx + s * dy, -s * dx + c * dy


def nearest_in_robot_frame(pose, named_xy, k=3):
    """The k closest of [(name, (x, y)), ...] as (distance, name, ahead, left)."""
    rows = []
    for name, (x, y) in named_xy:
        a, l = to_robot_frame(pose, x, y)
        rows.append((math.hypot(a, l), name, a, l))
    rows.sort()
    return rows[:k]


def patrol_waypoints(half_width_x, depth_per_side, own_side, wall_y, margin=0.55):
    """Loop of well-spaced (x, y) patrol waypoints covering `own_side` of the arena."""
    x_lo = -half_width_x + margin
    x_hi = half_width_x - margin
    y_near = wall_y + own_side * margin
    y_far = wall_y + own_side * (depth_per_side - margin)
    y_mid = 0.5 * (y_near + y_far)
    return [
        (round(x_lo, 2), round(y_near, 2)),
        (round(0.0, 2), round(y_mid, 2)),
        (round(x_hi, 2), round(y_near, 2)),
        (round(x_hi, 2), round(y_far, 2)),
        (round(0.0, 2), round(y_far, 2)),
        (round(x_lo, 2), round(y_far, 2)),
    ]


def _footprint_cost_stats(cost, resolution, origin_xy, px, py, pyaw,
                          lethal=100, half_x=0.17, half_y=0.12):
    """Return (max_val, mean_val, center_val, n_lethal100) across a dense 21-point footprint."""
    ox, oy = origin_xy
    h, w = cost.shape
    c, s = math.cos(pyaw), math.sin(pyaw)
    pts = (
        (-half_x, -half_y), (-0.5 * half_x, -half_y), (0.0, -half_y), (0.5 * half_x, -half_y), (half_x, -half_y),
        (-half_x,  half_y), (-0.5 * half_x,  half_y), (0.0,  half_y), (0.5 * half_x,  half_y), (half_x,  half_y),
        (-half_x, -0.5 * half_y), (-half_x, 0.0), (-half_x, 0.5 * half_y),
        ( half_x, -0.5 * half_y), ( half_x, 0.0), ( half_x, 0.5 * half_y),
        (-0.5 * half_x, 0.0), (0.0, 0.0), (0.5 * half_x, 0.0),
        (0.0, -0.5 * half_y), (0.0, 0.5 * half_y),
    )
    vals = []
    for lx, ly in pts:
        wx = px + c * lx - s * ly
        wy = py + s * lx + c * ly
        ci = int((wx - ox) / resolution)
        ri = int((wy - oy) / resolution)
        if 0 <= ri < h and 0 <= ci < w:
            v = int(cost[ri, ci])
            vals.append(99 if v < 0 else v)
        else:
            vals.append(100)
    cci = int((px - ox) / resolution)
    cri = int((py - oy) / resolution)
    if 0 <= cri < h and 0 <= cci < w:
        cv = int(cost[cri, cci])
        center_val = 99 if cv < 0 else cv
    else:
        center_val = 100
    n_lethal100 = sum(1 for v in vals if v >= lethal)
    return max(vals), sum(vals) / len(vals), center_val, n_lethal100


def _sample_footprint_cost(cost, resolution, origin_xy, px, py, pyaw, half_x=0.17, half_y=0.12):
    """Return (max_cell_cost, mean_cell_cost) across the robot footprint outline."""
    max_val, mean_val, _, _ = _footprint_cost_stats(
        cost, resolution, origin_xy, px, py, pyaw, half_x=half_x, half_y=half_y
    )
    return max_val, mean_val


def best_escape_twist(cost, resolution, origin_xy, x, y, yaw, dur=1.1, veto=None,
                      clearance_thresh=100):
    """Choose a short recovery (vx, wz) that increases clearance from obstacle cost bands.

    veto(vx, wz) -> True rejects a candidate (e.g. it would hit a cube, which the costmap does
    not contain). When a veto is given and EVERY candidate is rejected, returns None."""
    init_clear = nearest_blocked(cost, resolution, origin_xy, x, y, search=0.6,
                                 thresh=clearance_thresh)
    init_clear = 0.6 if init_clear is None else init_clear
    cands = (
        (0.12, 0.0),
        (-0.12, 0.0),
        (0.12, 0.35),
        (0.12, -0.35),
        (-0.12, 0.35),
        (-0.12, -0.35),
        (0.11, 0.60),
        (0.11, -0.60),
        (-0.11, 0.60),
        (-0.11, -0.60),
        (0.09, 0.80),
        (0.09, -0.80),
        (-0.09, 0.80),
        (-0.09, -0.80),
    )
    best_score = -1e9
    best_cmd = (-0.16, 0.0)
    found = False
    dt = dur / 5.0
    for vx, wz in cands:
        if veto is not None and veto(vx, wz):
            continue
        px, py, pyaw = x, y, yaw
        mid_max = 0
        for step in range(5):
            pyaw += wz * dt
            px += vx * math.cos(pyaw) * dt
            py += vx * math.sin(pyaw) * dt
            sm, _ = _sample_footprint_cost(cost, resolution, origin_xy, px, py, pyaw)
            if step < 4:
                mid_max = max(mid_max, sm)
        end_max, end_mean = _sample_footprint_cost(cost, resolution, origin_xy, px, py, pyaw)
        end_pad_n100 = _footprint_cost_stats(
            cost, resolution, origin_xy, px, py, pyaw, half_x=0.18, half_y=0.13
        )[3]
        end_clear = nearest_blocked(cost, resolution, origin_xy, px, py, search=0.6,
                                    thresh=clearance_thresh)
        end_clear = 0.6 if end_clear is None else end_clear
        score = (
            16.0 * (end_clear - init_clear)
            + 6.0 * end_clear
            - 0.08 * end_max
            - 0.04 * end_mean
            - 0.015 * mid_max
            - 40.0 * end_pad_n100
            + (0.06 if vx > 0 else 0.0)
        )
        if score > best_score:
            best_score = score
            best_cmd = (vx, wz)
            found = True
    if veto is not None and not found:
        return None
    return best_cmd


# ---------------------------------------------------------------------------------------------
# Stuck recovery: back out along our own trail, never into a cube / the wall / a lethal cell
# ---------------------------------------------------------------------------------------------
FOOT_HX, FOOT_HY = 0.16, 0.11      # LIMO Pro chassis half-length / half-width (base_link centred)


def rect_gap(pose, px, py, hx=FOOT_HX, hy=FOOT_HY):
    """Distance (m) from the world point (px, py) to the chassis rectangle at pose=(x, y, yaw);
    0 if the point is under the chassis. A 3 cm cube touches the chassis when this is ~0.015."""
    a, l = to_robot_frame(pose, px, py)
    return math.hypot(max(abs(a) - hx, 0.0), max(abs(l) - hy, 0.0))


def predict_poses(pose, v, w, horizon=0.7, dt=0.1):
    """Unicycle roll-out of the command (v m/s, w rad/s): the poses after dt, 2dt, ... horizon."""
    x, y, th = pose
    out = []
    for _ in range(max(1, int(round(horizon / dt)))):
        th += w * dt
        x += v * math.cos(th) * dt
        y += v * math.sin(th) * dt
        out.append((x, y, th))
    return out


def motion_hits(pose, v, w, pts, horizon=0.7, dt=0.1, margin=0.03):
    """Index into `pts` [(x, y), ...] of the first point the command (v, w) would drive the
    chassis into (closer than `margin` AND closer than it is now), or None.
    Points the robot is already next to but moving away from / sliding past are not flagged."""
    if not pts or (abs(v) < 0.02 and abs(w) < 0.20):
        return None
    now = [rect_gap(pose, x, y) for x, y in pts]
    for p in predict_poses(pose, v, w, horizon, dt):
        for i, (x, y) in enumerate(pts):
            g = rect_gap(p, x, y)
            if g < margin and g < now[i] - 0.002:
                return i
    return None


def wall_gap(pose, wall_y, own_side, hx=FOOT_HX, hy=FOOT_HY):
    """Smallest distance from any chassis corner to the central wall line (own side only)."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    best = 9.0
    for lx, ly in ((hx, hy), (hx, -hy), (-hx, hy), (-hx, -hy)):
        wy = pose[1] + s * lx + c * ly
        best = min(best, (wall_y - wy) * (-own_side))
    return best


def grid_motion_ok(cost, resolution, origin_xy, pose, v, w, horizon=0.6, dt=0.1, lethal=100):
    """False if rolling out (v, w) puts the chassis perimeter into a lethal (100) cell or the
    robot center into an inscribed/lethal (>=99) cell, or fails to improve when starting blocked."""
    cur_max, cur_mean, cur_center, cur_n100 = _footprint_cost_stats(
        cost, resolution, origin_xy, pose[0], pose[1], pose[2], lethal=lethal
    )
    cur_blocked = (cur_n100 > 0 or cur_center >= 99)
    best_n100 = cur_n100
    left_center99 = False
    end_mean, end_center, end_n100 = cur_mean, cur_center, cur_n100
    for x, y, th in predict_poses(pose, v, w, horizon, dt):
        _m, mean, center, n100 = _footprint_cost_stats(
            cost, resolution, origin_xy, x, y, th, lethal=lethal
        )
        if not cur_blocked:
            if n100 > 0 or center >= 99:
                return False
        else:
            if n100 > best_n100:
                return False
            if cur_center >= 99:
                if center < 99:
                    left_center99 = True
                elif left_center99:
                    return False
        best_n100 = min(best_n100, n100)
        end_mean, end_center, end_n100 = mean, center, n100
    if cur_blocked:
        if not (
            end_n100 < cur_n100
            or (cur_center >= 99 and end_center < 99)
            or end_mean < cur_mean - 1.0
        ):
            return False
    return True


def reverse_cmd(pose, target_xy, v=0.10, k=1.6, wmax=0.45):
    """(vx<0, wz) that drives the robot BACKWARDS toward target_xy (pure pursuit, reversed).
    When the target is far off the rear axis the speed drops so the robot steers before it travels."""
    a, l = to_robot_frame(pose, target_xy[0], target_xy[1])
    e = wrap_angle(math.atan2(l, a) - math.pi)       # 0 when the target is straight behind
    w = max(-wmax, min(wmax, k * e))
    vx = -v * max(0.35, math.cos(e)) if abs(e) < 1.2 else -v * 0.35
    return vx, w


def seg_point_dist(a, b, p):
    """Distance from point p to the segment a-b (all (x, y))."""
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / L2))
    return math.hypot(p[0] - (ax + t * dx), p[1] - (ay + t * dy))


def dedupe_cubes(cubes, radius=0.18, prefer=None):
    """Merge duplicate detections: same colour closer than `radius` is ONE cube. The first in the
    list wins (the detector lists older tracks first); `prefer` (a cube id, e.g. the current
    target) always wins so a target is never merged away under the robot."""
    order = sorted(cubes, key=lambda c: 0 if c.get("id") == prefer else 1)   # stable
    kept = []
    for c in order:
        if any(k["color"] == c["color"] and math.hypot(k["x"] - c["x"], k["y"] - c["y"]) < radius
               for k in kept):
            continue
        kept.append(c)
    kept_ids = {k["id"] for k in kept}
    return [c for c in cubes if c["id"] in kept_ids]


class Trail:
    """Breadcrumbs of where the robot has been, so a stall can be undone by driving back along them."""

    def __init__(self, maxlen=400, min_step=0.04, min_turn=0.35):
        self.pts, self.maxlen, self.min_step, self.min_turn = [], maxlen, min_step, min_turn
        self._lock = threading.Lock()

    def add(self, pose):
        with self._lock:
            if self.pts:
                lx, ly, lyaw = self.pts[-1]
                if (math.hypot(pose[0] - lx, pose[1] - ly) < self.min_step
                        and abs(wrap_angle(pose[2] - lyaw)) < self.min_turn):
                    return
            self.pts.append((pose[0], pose[1], pose[2]))
            if len(self.pts) > self.maxlen:
                del self.pts[: len(self.pts) - self.maxlen]

    def clear(self):
        with self._lock:
            self.pts = []

    def retrace(self, cur_xy, max_len=0.6, spacing=0.08):
        """Positions to drive back through, nearest first: the trail walked backwards, thinned to
        `spacing`, until the path is `max_len` long."""
        with self._lock:
            pts = list(self.pts)
        out, last, length = [], cur_xy, 0.0
        for x, y, _ in reversed(pts):
            d = math.hypot(x - last[0], y - last[1])
            if d < spacing:
                continue
            length += d
            out.append((x, y))
            last = (x, y)
            if length >= max_len:
                break
        return out


if __name__ == "__main__":
    here = (0.0, -0.8, 0.0)
    assert stall_action(here, (0.0, -0.78, 0.02), cleared=False) == "clear"
    assert stall_action(here, (0.0, -0.78, 0.02), cleared=True) == "abort"
    assert stall_action(here, (0.3, -0.8, 0.0), cleared=True) == "ok"          # drove
    assert stall_action(here, (0.0, -0.8, 1.0), cleared=True) == "ok"          # rotated
    # yaw wrap-around: 3.1 -> -3.1 rad is a 0.08 rad turn, not 6.2
    assert stall_action((0, 0, 3.1), (0, 0, -3.1), cleared=False) == "clear"
    # yaw wrap-around: a real 1 rad turn across the +-pi seam counts as progress
    assert stall_action((0, 0, 3.0), (0, 0, -2.28), cleared=True) == "ok"
    # spin-in-place without translation is flagged when allow_turn_only=False
    assert stall_action((0, 0, 0), (0.01, 0.0, 1.2), cleared=False, allow_turn_only=False) == "clear"
    assert stall_action((0, 0, 0), (0.01, 0.0, 1.2), cleared=True, allow_turn_only=False) == "abort"
    print("stall_action ok")
    # robot at origin facing north: a point 1 m north is 1 m ahead, a point 1 m west is 1 m left
    a, l = to_robot_frame((0.0, 0.0, math.pi / 2), 0.0, 1.0)
    assert abs(a - 1) < 1e-9 and abs(l) < 1e-9
    a, l = to_robot_frame((0.0, 0.0, math.pi / 2), -1.0, 0.0)
    assert abs(a) < 1e-9 and abs(l - 1) < 1e-9
    a, l = to_robot_frame((1.0, 1.0, 0.0), 2.0, 0.5)   # facing east: ahead 1, right 0.5 => left -0.5
    assert abs(a - 1) < 1e-9 and abs(l + 0.5) < 1e-9
    rows = nearest_in_robot_frame((0, 0, 0.0), [("far", (5, 0)), ("near", (0.2, 0.1)), ("mid", (1, 1))], k=2)
    assert [r[1] for r in rows] == ["near", "mid"], rows
    print("robot-frame helpers ok")
    assert abs(wrap_angle(3 * math.pi / 2) + math.pi / 2) < 1e-9 and abs(wrap_angle(0.3) - 0.3) < 1e-12
    c = np.zeros((40, 40), dtype=np.int16)               # 4 m x 4 m, 0.1 m cells, origin (0, 0)
    assert clear_circle(c, 0.1, (0, 0), 2.0, 2.0, 0.24)  # empty
    c[20, 25] = 100                                       # lethal cell centred ~(2.55, 2.05): 0.5 m away
    assert clear_circle(c, 0.1, (0, 0), 2.0, 2.0, 0.24)
    c[20, 22] = 99                                        # inscribed cell centred (2.25, 2.05): 0.26 m away
    assert clear_circle(c, 0.1, (0, 0), 2.0, 2.0, 0.24)   # just outside the circle
    assert not clear_circle(c, 0.1, (0, 0), 2.0, 2.0, 0.30)   # inside a bigger circle
    c[20, 21] = 98                                        # high but NOT inscribed: allowed
    assert clear_circle(c, 0.1, (0, 0), 2.0, 2.0, 0.24)
    c[20, 21] = 99
    assert not clear_circle(c, 0.1, (0, 0), 2.0, 2.0, 0.24)   # cell centred (2.15, 2.05): 0.16 m away
    assert not clear_circle(c, 0.1, (0, 0), 9.0, 9.0, 0.24)   # robot outside the map: not clear
    print("clear_circle ok")
    c2 = np.zeros((40, 40), dtype=np.int16)
    assert nearest_blocked(c2, 0.1, (0, 0), 2.0, 2.0) is None
    c2[20, 25] = 100                                      # cell centre (2.55, 2.05)
    d = nearest_blocked(c2, 0.1, (0, 0), 2.0, 2.0)
    assert abs(d - math.hypot(0.55, 0.05)) < 1e-9, d
    assert nearest_blocked(c2, 0.1, (0, 0), 2.0, 2.0, search=0.3) is None   # beyond the search range
    assert nearest_blocked(c2, 0.1, (0, 0), 9.0, 9.0) is None               # outside the map
    print("nearest_blocked ok")
    pts = patrol_waypoints(2.0, 2.5, own_side=-1, wall_y=0.0, margin=0.55)
    assert len(pts) == 6
    assert all(-1.45 <= x <= 1.45 and -1.95 <= y <= -0.55 for x, y in pts), pts
    pts_pos = patrol_waypoints(2.0, 2.5, own_side=1, wall_y=0.0, margin=0.55)
    assert all(0.55 <= y <= 1.95 for _, y in pts_pos), pts_pos
    print("patrol_waypoints ok")
    # Escape helper: hugging south wall on right -> steer away from wall (move y up)
    cw = np.zeros((40, 40), dtype=np.int16)
    cw[:12, :] = 100  # south wall up to y = 1.2
    vx, wz = best_escape_twist(cw, 0.1, (0, 0), 2.0, 1.26, 0.0)
    assert vx != 0.0 and ((vx > 0 and wz > 0) or (vx < 0 and wz < 0)), (vx, wz)
    # Obstacle straight ahead -> back away (vx < 0)
    ca = np.zeros((40, 40), dtype=np.int16)
    ca[18:23, 21:24] = 100
    vx2, wz2 = best_escape_twist(ca, 0.1, (0, 0), 2.0, 2.0, 0.0)
    assert vx2 < 0, (vx2, wz2)
    print("best_escape_twist ok")

    # ---- stuck-recovery helpers ----
    P0 = (0.0, 0.0, 0.0)
    assert abs(rect_gap(P0, 0.5, 0.0) - 0.34) < 1e-9 and rect_gap(P0, 0.05, 0.02) == 0.0
    assert abs(rect_gap(P0, 0.0, 0.25) - 0.14) < 1e-9
    # driving straight at a cube: flagged only when it is within reach of the 0.7 s roll-out
    assert motion_hits(P0, 0.45, 0.0, [(0.5, 0.0)]) == 0          # 0.315 m travel -> gap 0.025
    assert motion_hits(P0, 0.20, 0.0, [(0.5, 0.0)]) is None
    assert motion_hits(P0, 0.45, 0.0, [(0.5, 0.20)]) is None      # passes 9 cm to the side
    assert motion_hits(P0, 0.20, 0.0, [(0.0, 0.13)]) is None      # already beside it, sliding past
    assert motion_hits(P0, 0.0, 0.0, [(0.2, 0.0)]) is None        # not moving
    # spinning in place sweeps the corners (0.194 m) over a cube 0.21 m to the side
    assert motion_hits(P0, 0.0, 1.3, [(0.0, 0.21)]) == 0
    assert motion_hits(P0, 0.0, 1.3, [(0.0, 0.30)]) is None
    # backing AWAY from a cube it touches is fine, backing INTO one is not
    assert motion_hits(P0, -0.14, 0.0, [(0.19, 0.0)], margin=0.05) is None
    assert motion_hits(P0, -0.14, 0.0, [(-0.25, 0.0)], margin=0.05) == 0
    print("motion_hits ok")
    # wall: own side y<0, facing the wall (yaw +pi/2) 0.30 m away -> nose is 0.14 m from the wall line
    assert abs(wall_gap((0.0, -0.30, math.pi / 2), 0.0, -1) - 0.14) < 1e-9
    assert abs(wall_gap((0.0, 0.30, -math.pi / 2), 0.0, 1) - 0.14) < 1e-9
    print("wall_gap ok")
    # reverse pure pursuit: from an offset, back through a short curved trail, never driving forward
    pose, tr = [0.0, 0.0, 0.0], [(-0.15, 0.02), (-0.30, 0.08), (-0.45, 0.20), (-0.55, 0.35)]
    for _ in range(600):
        while tr and math.hypot(tr[0][0] - pose[0], tr[0][1] - pose[1]) < 0.08:
            tr.pop(0)
        if not tr:
            break
        tgt = next((q for q in tr if math.hypot(q[0] - pose[0], q[1] - pose[1]) >= 0.10), tr[-1])
        v, w = reverse_cmd(tuple(pose), tgt)
        assert v < 0
        pose[2] += w * 0.05
        pose[0] += v * math.cos(pose[2]) * 0.05
        pose[1] += v * math.sin(pose[2]) * 0.05
    assert not tr, ("reverse pursuit did not finish the trail", pose, tr)
    print("reverse_cmd ok")
    # a robot sitting in the inscribed band may reverse out of it, but not deeper in
    g = np.zeros((40, 40), dtype=np.int16)           # 0.05 m cells, origin (0, 0)
    g[:, 30:] = 100                                  # lethal wall for x >= 1.5
    assert grid_motion_ok(g, 0.05, (0, 0), (1.0, 1.0, 0.0), 0.14, 0.0)             # nose 0.34 m short
    assert not grid_motion_ok(g, 0.05, (0, 0), (1.3, 1.0, 0.0), 0.30, 0.0)         # would drive in
    assert grid_motion_ok(g, 0.05, (0, 0), (1.36, 1.0, 0.0), -0.14, 0.0)          # nose touching: back out
    assert not grid_motion_ok(g, 0.05, (0, 0), (1.36, 1.0, 0.0), 0.14, 0.0)       # nose at 100: driving deeper is rejected
    g_cube = np.zeros((40, 40), dtype=np.int16)
    g_cube[22, 21] = 100  # 0.05 m lethal cell at (1.05..1.10, 1.10..1.15): along side edge at (1.08, 1.11)
    assert _footprint_cost_stats(g_cube, 0.05, (0, 0), 1.0, 1.0, 0.0)[3] >= 1

    # Regression: robot docked facing wall at (0.36, 0.22, -pi/2) with wall+cube 99-halo on perimeter
    g_trap = np.zeros((60, 60), dtype=np.int16)  # res=0.05, origin=(-1.5, -1.5)
    for ri in range(60):
        wy = -1.5 + (ri + 0.5) * 0.05
        for ci in range(60):
            wx = -1.5 + (ci + 0.5) * 0.05
            d_min = min(
                max(0.0, wy),  # wall at y <= 0.0
                math.hypot(wx - 0.19, wy - 0.18),  # cube to the right
                math.hypot(wx - 0.22, wy - 0.43),  # rear-right cube halo
            )
            if d_min <= 0.01:
                g_trap[ri, ci] = 100
            elif d_min <= 0.13:
                g_trap[ri, ci] = 99
            elif d_min <= 0.25:
                g_trap[ri, ci] = int(98 * math.exp(-5.5 * (d_min - 0.13)))
    assert grid_motion_ok(g_trap, 0.05, (-1.5, -1.5), (0.36, 0.22, -math.pi / 2), -0.10, -0.75)
    esc = best_escape_twist(g_trap, 0.05, (-1.5, -1.5), 0.36, 0.22, -math.pi / 2, dur=0.5)
    assert esc is not None and esc[0] < 0.0, f"expected reverse escape twist, got {esc}"
    print("grid_motion_ok ok")
    assert abs(seg_point_dist((0, 0), (1, 0), (0.5, 0.3)) - 0.3) < 1e-9
    assert abs(seg_point_dist((0, 0), (1, 0), (2.0, 0.0)) - 1.0) < 1e-9
    cs = [{"id": "cube_8", "color": "red", "x": 0.84, "y": 0.73},
          {"id": "cube_9", "color": "red", "x": 0.99, "y": 0.78},      # duplicate track, 0.16 m away
          {"id": "cube_3", "color": "blue", "x": 0.90, "y": 0.75},     # other colour: kept
          {"id": "cube_4", "color": "red", "x": -0.5, "y": 0.5}]
    assert [c["id"] for c in dedupe_cubes(cs)] == ["cube_8", "cube_3", "cube_4"]
    assert [c["id"] for c in dedupe_cubes(cs, prefer="cube_9")] == ["cube_9", "cube_3", "cube_4"]
    print("dedupe_cubes ok")
    tr = Trail(min_step=0.04)
    for i in range(11):
        tr.add((0.1 * i, 0.0, 0.0))
    tr.add((1.0, 0.0, 0.0))                          # duplicate pose: ignored
    assert len(tr.pts) == 11
    rt = tr.retrace((1.0, 0.0), max_len=0.35)
    assert [round(p[0], 2) for p in rt] == [0.9, 0.8, 0.7, 0.6], rt   # newest first, stops at 0.35 m
    assert Trail().retrace((0, 0)) == []
    print("Trail ok")
    # veto: every escape direction vetoed -> None; a partial veto changes the choice
    ca = np.zeros((40, 40), dtype=np.int16)
    ca[18:23, 21:24] = 100                            # obstacle straight ahead -> normally back away
    assert best_escape_twist(ca, 0.1, (0, 0), 2.0, 2.0, 0.0, veto=lambda a, b: True) is None
    free = best_escape_twist(ca, 0.1, (0, 0), 2.0, 2.0, 0.0, veto=lambda a, b: a < 0)
    assert free is not None and free[0] > 0, free
    print("best_escape_twist veto ok")
