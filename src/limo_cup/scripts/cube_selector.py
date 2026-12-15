#!/usr/bin/env python3
"""Task selection: which cube to collect next.

Pure-Python core (select_cube) so it can be unit-tested without ROS.
Cubes are dicts: {"id", "color", "x", "y"} in the map frame.

Score = points / (1 + path_cost) - risk penalty - failure penalty.
Only cubes on our own side are candidates (cubes already on the other side
cost nothing and must not be touched).
"""
import math

POINTS = {"red": 5, "blue": 3, "green": 2, "yellow": 1}


def on_own_side(cube, own_side, wall_y=0.0):
    return (cube["y"] - wall_y) * own_side > 0


def cube_clear_of_walls(cube, arena, cube_size, min_clearance):
    """Whether a cube is far enough inside the arena to be picked without hitting a wall."""
    wall_half_thickness = arena["wall_thickness"] / 2
    cube_half_size = cube_size / 2
    required_center_clearance = wall_half_thickness + cube_half_size + min_clearance
    x_clearance = arena["half_width_x"] - abs(cube["x"])
    y_offset = cube["y"] - arena["wall_y"]
    center_wall_clearance = abs(y_offset)
    outer_y_clearance = arena["depth_per_side"] - abs(y_offset)
    return min(x_clearance, center_wall_clearance, outer_y_clearance) >= required_center_clearance


def dist_to_nearest_obstacle(cube, obstacles):
    """obstacles: list of (x, y, radius) circles approximating each obstacle."""
    if not obstacles:
        return float("inf")
    return min(math.hypot(cube["x"] - ox, cube["y"] - oy) - r for ox, oy, r in obstacles)


def cube_score(cube, robot_xy, obstacles, failures, risk_dist=0.35, fail_penalty=0.7):
    pts = POINTS[cube["color"]]
    d = math.hypot(cube["x"] - robot_xy[0], cube["y"] - robot_xy[1])
    score = pts / (1.0 + d)
    # Cubes hugging an obstacle risk an obstacle collision (3 pts penalty).
    clearance = dist_to_nearest_obstacle(cube, obstacles)
    if clearance < risk_dist:
        score -= 3.0 / (1.0 + d) * (1.0 - max(clearance, 0.0) / risk_dist) * 0.5
    # Back off cubes we repeatedly failed to grasp.
    score *= fail_penalty ** failures.get(cube["id"], 0)
    return score


def select_cube(cubes, robot_xy, own_side, obstacles=(), failures=None,
                wall_y=0.0, max_failures=3, arena=None, cube_size=0.03,
                min_wall_clearance=0.01, prefer_id=None, prefer_bonus=0.08):
    """Return the best cube dict, or None if nothing worth collecting."""
    failures = failures or {}
    candidates = [c for c in cubes
                  if on_own_side(c, own_side, wall_y)
                  and (arena is None or cube_clear_of_walls(
                      c, arena, cube_size, min_wall_clearance))
                  and failures.get(c["id"], 0) < max_failures]
    if not candidates:
        return None
    def _rank(c):
        score = cube_score(c, robot_xy, obstacles, failures)
        if prefer_id is not None and c["id"] == prefer_id and failures.get(prefer_id, 0) == 0:
            score += prefer_bonus
        return score

    return max(candidates, key=_rank)


def cube_approach_candidates(cube, robot_xy, arena, own_side, standoff=0.30,
                             fail_n=0, wall_band=0.28):
    """Return (candidates, wall_face_yaw) for approaching `cube` to pick it.

    When `cube` sits within `wall_band` of any arena wall, candidates are placed
    on the room-interior side so the robot approaches facing the wall (gripper
    fingers open parallel to the wall rather than hitting it), and
    `wall_face_yaw` is that inward-facing heading; otherwise `wall_face_yaw` is
    None and all 8 angles around the cube are tried.
    """
    wall_y = arena["wall_y"]
    hx = arena["half_width_x"] - 0.25
    y_lo = wall_y - arena["depth_per_side"] + 0.25 if own_side < 0 else wall_y + 0.22
    y_hi = wall_y - 0.22 if own_side < 0 else wall_y + arena["depth_per_side"] - 0.25

    nx, ny = 0.0, 0.0
    dy_center = cube["y"] - wall_y
    if abs(dy_center) < wall_band:
        ny += float(own_side)
    if arena["depth_per_side"] - abs(dy_center) < wall_band:
        ny -= float(own_side)
    if arena["half_width_x"] + cube["x"] < wall_band:
        nx += 1.0
    if arena["half_width_x"] - cube["x"] < wall_band:
        nx -= 1.0

    if nx != 0.0 or ny != 0.0:
        wall_face_yaw = math.atan2(-ny, -nx)
        degs = [0, 18, -18, 35, -35]
        if fail_n:
            shift = fail_n % len(degs)
            degs = degs[shift:] + degs[:shift]
        cands = []
        for off in (max(standoff, 0.34), standoff):
            for deg in degs:
                th = wall_face_yaw + math.radians(deg)
                cx = max(-hx, min(hx, cube["x"] - off * math.cos(th)))
                cy = max(y_lo, min(y_hi, cube["y"] - off * math.sin(th)))
                cands.append((cx, cy))
        return cands, wall_face_yaw

    base_yaw = math.atan2(cube["y"] - robot_xy[1], cube["x"] - robot_xy[0])
    degs = [0, 45, -45, 90, -90, 135, -135, 180]
    if fail_n:
        shift = fail_n % len(degs)
        degs = degs[shift:] + degs[:shift]
    cands = []
    for deg in degs:
        th = base_yaw + math.radians(deg)
        cx = max(-hx, min(hx, cube["x"] - standoff * math.cos(th)))
        cy = max(y_lo, min(y_hi, cube["y"] - standoff * math.sin(th)))
        cands.append((cx, cy))
    return cands, None


def update_transferred(transferred, absent_since, own_ids, now, absent_timeout=2.0):
    """Expire transferred cube IDs once absent from own_side for `absent_timeout` s.

    While a transferred cube still appears in own_ids (e.g. a decaying camera
    track), it stays suppressed. Once it truly leaves own_side for >= 2 s and is
    later seen on own_side again (opponent transferred it back), it can be
    selected again.
    """
    for cid in list(transferred):
        if cid in own_ids:
            absent_since.pop(cid, None)
        else:
            t0 = absent_since.setdefault(cid, now)
            if now - t0 >= absent_timeout:
                transferred.discard(cid)
                absent_since.pop(cid, None)


def wall_transfer_pose(cube_xy, own_side, wall_y=0.0, standoff=0.30):
    """Chassis pose (x, y, yaw) facing the wall at the cube's x, `standoff` away."""
    y = wall_y + own_side * standoff
    yaw = math.pi / 2 if own_side < 0 else -math.pi / 2  # face toward the wall
    return (cube_xy[0], y, yaw)


if __name__ == "__main__":
    cubes = [
        {"id": "r", "color": "red", "x": -1.2, "y": -1.0},
        {"id": "y", "color": "yellow", "x": 0.1, "y": -0.5},
        {"id": "opp", "color": "red", "x": 0.0, "y": 1.0},
    ]
    best = select_cube(cubes, (0.0, -0.8), own_side=-1)
    assert best["id"] == "r", best
    assert select_cube([cubes[2]], (0, -0.8), own_side=-1) is None
    print("selector ok ->", best["id"])
