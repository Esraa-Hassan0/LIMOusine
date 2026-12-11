"""Small pure-Python navigation helpers (no ROS), so they can be unit-tested."""
import math

import numpy as np


def stall_action(prev, cur, cleared, min_move=0.10, min_turn=0.35):
    """Decide what to do about a goal that may be stalled.

    prev, cur : (x, y, yaw) of the robot at the start / end of one check window.
    cleared   : True if the costmaps were already cleared during this goal.

    Returns "ok"    - the robot moved >= min_move m or turned >= min_turn rad: progress.
            "clear" - no progress, first time: clear the costmaps (stale obstacle
                      cells under the robot can make DWA reject every trajectory).
            "abort" - no progress even after clearing: give up on the goal early.
    Turning counts as progress because the robot must rotate toward the goal
    before it can drive, which takes a few seconds with no translation.
    """
    moved = math.hypot(cur[0] - prev[0], cur[1] - prev[1])
    d = cur[2] - prev[2]
    turned = abs(math.atan2(math.sin(d), math.cos(d)))
    if moved >= min_move or turned >= min_turn:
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


def _sample_footprint_cost(cost, resolution, origin_xy, px, py, pyaw, half_x=0.16, half_y=0.11):
    """Return (max_cell_cost, mean_cell_cost) across the robot footprint outline."""
    ox, oy = origin_xy
    h, w = cost.shape
    c, s = math.cos(pyaw), math.sin(pyaw)
    pts = (
        (0.0, 0.0),
        (half_x, half_y), (half_x, -half_y), (-half_x, half_y), (-half_x, -half_y),
        (half_x, 0.0), (-half_x, 0.0), (0.0, half_y), (0.0, -half_y),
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
    return max(vals), sum(vals) / len(vals)


def best_escape_twist(cost, resolution, origin_xy, x, y, yaw, dur=1.1,
                      avoid_pts=(), avoid_radius=0.26):
    """Choose a short recovery (vx, wz) maximizing clearance from lethal cells and `avoid_pts`."""
    init_clear = nearest_blocked(cost, resolution, origin_xy, x, y, search=0.6, thresh=100)
    init_clear = 0.6 if init_clear is None else init_clear
    avoid_pts = tuple(avoid_pts)
    avoid_cap = avoid_radius + 0.10
    init_avoid = min(
        (math.hypot(x - ax, y - ay) for ax, ay in avoid_pts),
        default=avoid_cap,
    )
    init_avoid_c = min(init_avoid, avoid_cap)
    cands = (
        (0.18, 0.0),
        (-0.18, 0.0),
        (0.16, 0.90),
        (0.16, -0.90),
        (-0.16, 0.90),
        (-0.16, -0.90),
        (0.0, 1.10),
        (0.0, -1.10),
    )
    best_score = -1e9
    best_cmd = (-0.16, 0.0)
    dt = dur / 5.0
    for vx, wz in cands:
        px, py, pyaw = x, y, yaw
        mid_max = 0
        min_avoid = avoid_cap
        for step in range(5):
            pyaw += wz * dt
            px += vx * math.cos(pyaw) * dt
            py += vx * math.sin(pyaw) * dt
            sm, _ = _sample_footprint_cost(cost, resolution, origin_xy, px, py, pyaw)
            if step < 4:
                mid_max = max(mid_max, sm)
            if avoid_pts:
                d_av = min(math.hypot(px - ax, py - ay) for ax, ay in avoid_pts)
                if d_av < min_avoid:
                    min_avoid = d_av
        end_max, end_mean = _sample_footprint_cost(cost, resolution, origin_xy, px, py, pyaw)
        end_clear = nearest_blocked(cost, resolution, origin_xy, px, py, search=0.6, thresh=100)
        end_clear = 0.6 if end_clear is None else end_clear
        avoid_score = 0.0
        if avoid_pts:
            end_avoid = min(math.hypot(px - ax, py - ay) for ax, ay in avoid_pts)
            avoid_score = (
                20.0 * (min(end_avoid, avoid_cap) - init_avoid_c)
                - 25.0 * max(0.0, avoid_radius - min_avoid)
            )
        score = (
            16.0 * (end_clear - init_clear)
            + 6.0 * end_clear
            + avoid_score
            - 0.08 * end_max
            - 0.04 * end_mean
            - 0.015 * mid_max
            + (0.06 if vx > 0 else 0.0)
            - (0.25 if vx == 0 else 0.0)
        )
        if score > best_score:
            best_score = score
            best_cmd = (vx, wz)
    return best_cmd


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
    assert (vx > 0 and wz > 0) or (vx < 0 and wz < 0), (vx, wz)
    # Obstacle straight ahead -> back away (vx < 0)
    ca = np.zeros((40, 40), dtype=np.int16)
    ca[18:23, 21:24] = 100
    vx2, wz2 = best_escape_twist(ca, 0.1, (0, 0), 2.0, 2.0, 0.0)
    assert vx2 < 0, (vx2, wz2)
    # Non-target cube straight ahead on empty costmap -> back away (vx < 0)
    vx3, wz3 = best_escape_twist(np.zeros((40, 40), dtype=np.int16), 0.1, (0, 0), 2.0, 2.0, 0.0,
                                 avoid_pts=((2.18, 2.0),))
    assert vx3 < 0, (vx3, wz3)
    print("best_escape_twist ok")
