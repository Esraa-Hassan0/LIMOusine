#!/usr/bin/env python3
"""Task selection: which cube to collect next.

Pure-Python core (select_cube) so it can be unit-tested without ROS.
Cubes are dicts: {"id", "color", "x", "y"} in the map frame.

Score = points / (1 + dist_weight * distance) - risk penalty - failure penalty.
A small dist_weight makes the colour dominate: when several cubes are in view the highest-scoring
colour is chosen even if a lower one is closer (distance only separates cubes of similar value).
dist_weight = 0 -> strictly highest colour first; 1 -> the old behaviour (nearest-ish).
Only cubes on our own side are candidates (cubes already on the other side
cost nothing and must not be touched).
"""
import math

POINTS = {"red": 5, "blue": 3, "green": 2, "yellow": 1}
DIST_WEIGHT = 0.15     # overridable with cube_dist_weight in config/arena.yaml


def on_own_side(cube, own_side, wall_y=0.0):
    return (cube["y"] - wall_y) * own_side > 0


def dist_to_nearest_obstacle(cube, obstacles):
    """obstacles: list of (x, y, radius) circles approximating each obstacle."""
    if not obstacles:
        return float("inf")
    return min(math.hypot(cube["x"] - ox, cube["y"] - oy) - r for ox, oy, r in obstacles)


def cube_score(cube, robot_xy, obstacles, failures, risk_dist=0.35, fail_penalty=0.7,
               dist_weight=DIST_WEIGHT):
    pts = POINTS[cube["color"]]
    d = math.hypot(cube["x"] - robot_xy[0], cube["y"] - robot_xy[1])
    disc = 1.0 + dist_weight * d
    score = pts / disc
    # Cubes hugging an obstacle risk an obstacle collision (3 pts penalty).
    clearance = dist_to_nearest_obstacle(cube, obstacles)
    if clearance < risk_dist:
        score -= 3.0 / disc * (1.0 - max(clearance, 0.0) / risk_dist) * 0.5
    # Back off cubes we repeatedly failed to grasp.
    score *= fail_penalty ** failures.get(cube["id"], 0)
    return score


def select_cube(cubes, robot_xy, own_side, obstacles=(), failures=None,
                wall_y=0.0, max_failures=3, dist_weight=DIST_WEIGHT):
    """Return the best cube dict, or None if nothing worth collecting."""
    failures = failures or {}
    candidates = [c for c in cubes
                  if on_own_side(c, own_side, wall_y)
                  and failures.get(c["id"], 0) < max_failures]
    if not candidates:
        return None
    return max(candidates,
               key=lambda c: cube_score(c, robot_xy, obstacles, failures, dist_weight=dist_weight))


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
    # both in plain sight: the far red beats the adjacent blue / yellow ...
    pair = [{"id": "b", "color": "blue", "x": 0.0, "y": -0.6},
            {"id": "far_r", "color": "red", "x": -1.3, "y": -1.4}]
    assert select_cube(pair, (0.0, -0.8), own_side=-1)["id"] == "far_r"
    # ... while the old distance weighting would have gone for the blue
    assert select_cube(pair, (0.0, -0.8), own_side=-1, dist_weight=1.0)["id"] == "b"
    print("selector ok ->", best["id"])
