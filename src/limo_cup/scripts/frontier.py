#!/usr/bin/env python3
"""Frontier exploration core (pure numpy, no ROS) - used by the mission FSM.

A frontier cell is a FREE cell with at least one UNKNOWN 4-neighbour.
Frontier cells are grouped into 8-connected clusters; we pick the best
reachable cluster on our own side of the wall.

Grid convention matches nav_msgs/OccupancyGrid: data[row, col], value -1 unknown,
0 free, 100 occupied; cell (r, c) is at (ox + (c+.5)*res, oy + (r+.5)*res).
"""
import math
from collections import deque

import numpy as np

UNKNOWN, FREE = -1, 0


def frontier_mask(grid):
    free = grid == FREE
    unk = grid == UNKNOWN
    near_unknown = np.zeros_like(unk)
    near_unknown[1:, :] |= unk[:-1, :]
    near_unknown[:-1, :] |= unk[1:, :]
    near_unknown[:, 1:] |= unk[:, :-1]
    near_unknown[:, :-1] |= unk[:, 1:]
    return free & near_unknown


def cluster_frontiers(mask, min_size=5):
    """8-connected clusters of True cells -> list of lists of (r, c)."""
    seen = np.zeros_like(mask, dtype=bool)
    h, w = mask.shape
    clusters = []
    for r0, c0 in zip(*np.nonzero(mask)):
        if seen[r0, c0]:
            continue
        q, comp = deque([(r0, c0)]), []
        seen[r0, c0] = True
        while q:
            r, c = q.popleft()
            comp.append((r, c))
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < h and 0 <= cc < w and mask[rr, cc] and not seen[rr, cc]:
                        seen[rr, cc] = True
                        q.append((rr, cc))
        if len(comp) >= min_size:
            clusters.append(comp)
    return clusters


def pick_frontier(grid, resolution, origin_xy, robot_xy, own_side=-1, wall_y=0.0,
                  wall_margin=0.25, min_size=5, blacklist=(), blacklist_radius=0.4,
                  min_robot_dist=0.5):
    """Return (x, y) world goal for the best frontier, or None if fully explored.

    Goals are restricted to our side of the wall (minus a margin) because the
    robot may not cross it, and skip blacklisted spots (previous tried goals).
    Frontiers closer than `min_robot_dist` to the robot are ignored: they come
    from the robot's own blind spots (cells around its body the lidar cannot
    see), "reaching" them reveals nothing, and picking them loops forever.
    The goal is the cluster cell nearest its centroid, so it is always a free cell.
    """
    ox, oy = origin_xy
    best, best_score = None, -math.inf
    for comp in cluster_frontiers(frontier_mask(grid), min_size):
        rs = np.array([p[0] for p in comp])
        cs = np.array([p[1] for p in comp])
        mr, mc = rs.mean(), cs.mean()
        i = int(np.argmin((rs - mr) ** 2 + (cs - mc) ** 2))
        x = ox + (cs[i] + 0.5) * resolution
        y = oy + (rs[i] + 0.5) * resolution
        if (y - wall_y) * own_side < wall_margin:
            continue  # on/over the wall or on the opponent side
        if any(math.hypot(x - bx, y - by) < blacklist_radius for bx, by in blacklist):
            continue
        dist = math.hypot(x - robot_xy[0], y - robot_xy[1])
        if dist < min_robot_dist:
            continue
        score = len(comp) * resolution / (1.0 + dist)  # big and close wins
        if score > best_score:
            best, best_score = (x, y), score
    return best


def snap_to_clear_cell(cost, resolution, origin_xy, x, y, max_cost=35, radius=0.8):
    """Move (x, y) to the nearest costmap cell that is safely clear of obstacles.

    `cost` is a 2-D array in nav_msgs/OccupancyGrid units (0 free .. 99 inscribed,
    100 lethal, -1 unknown). Frontiers sit at the edge of unknown space, which is
    right beside obstacles and walls, i.e. inside their inflated safety margin,
    where the robot's footprint touches the margin and DWA refuses every motion
    (the robot wedges itself). `max_cost` ~35 corresponds to roughly 0.28 m from
    an obstacle surface with inflation_radius 0.35 / cost_scaling_factor 6.

    Returns (x, y) of the closest acceptable cell centre within `radius`, or None.
    """
    ox, oy = origin_xy
    h, w = cost.shape
    c0 = int((x - ox) / resolution)
    r0 = int((y - oy) / resolution)
    n = int(math.ceil(radius / resolution))
    r_lo, r_hi = max(0, r0 - n), min(h, r0 + n + 1)
    c_lo, c_hi = max(0, c0 - n), min(w, c0 + n + 1)
    if r_lo >= r_hi or c_lo >= c_hi:
        return None
    win = cost[r_lo:r_hi, c_lo:c_hi]
    rr, cc = np.mgrid[r_lo:r_hi, c_lo:c_hi]
    cx = ox + (cc + 0.5) * resolution
    cy = oy + (rr + 0.5) * resolution
    d2 = (cx - x) ** 2 + (cy - y) ** 2
    ok = (win >= 0) & (win <= max_cost) & (d2 <= radius ** 2)
    if not ok.any():
        return None
    d2 = np.where(ok, d2, np.inf)
    k = np.unravel_index(int(np.argmin(d2)), d2.shape)
    return float(cx[k]), float(cy[k])


if __name__ == "__main__":
    # snap_to_clear_cell: goal inside a lethal blob is moved out to a clear cell.
    cost = np.zeros((40, 40), dtype=np.int16)       # 4 m x 4 m at 0.1 m, origin (0, 0)
    cost[15:25, 15:25] = 100                         # lethal blob
    cost[12:28, 12:28] = np.maximum(cost[12:28, 12:28], 60)   # high-cost margin around it
    # Deep inside a 1.6 m blob nothing clear is within the default 0.8 m: skip that frontier.
    assert snap_to_clear_cell(cost, 0.1, (0.0, 0.0), 2.0, 2.0) is None
    sx, sy = snap_to_clear_cell(cost, 0.1, (0.0, 0.0), 2.0, 2.0, radius=1.2)
    assert cost[int(sy / 0.1), int(sx / 0.1)] <= 35, (sx, sy)
    assert math.hypot(sx - 2.0, sy - 2.0) <= 1.2
    # Goal on the margin (cost 60), 0.2 m from clear floor: snaps to clear floor, close by.
    mx, my = snap_to_clear_cell(cost, 0.1, (0.0, 0.0), 1.35, 2.0)
    assert cost[int(my / 0.1), int(mx / 0.1)] <= 35 and math.hypot(mx - 1.35, my - 2.0) < 0.35
    # already-clear goal stays (to within one cell)
    kx, ky = snap_to_clear_cell(cost, 0.1, (0.0, 0.0), 0.55, 0.55)
    assert math.hypot(kx - 0.55, ky - 0.55) < 0.1
    # nothing clear nearby -> None (so the mission skips that frontier)
    assert snap_to_clear_cell(np.full((40, 40), 100, dtype=np.int16), 0.1, (0, 0), 2, 2) is None
    # unknown cells (-1) are never acceptable
    assert snap_to_clear_cell(np.full((40, 40), -1, dtype=np.int16), 0.1, (0, 0), 2, 2) is None
    # goal near the map edge must not crash
    assert snap_to_clear_cell(np.zeros((40, 40), dtype=np.int16), 0.1, (0, 0), 0.0, 0.0) is not None
    print("snap ok -> (%.2f, %.2f)" % (sx, sy))

    # Self-test on a synthetic map: own side is y<0, robot at origin-ish.
    res, h, w = 0.1, 50, 40            # 4 m x 5 m, origin (-2, -2.5)
    g = np.full((h, w), UNKNOWN, dtype=np.int8)
    g[10:25, 5:20] = FREE              # explored patch on own side (y in [-1.5, 0])
    goal = pick_frontier(g, res, (-2.0, -2.5), (-1.0, -0.8), own_side=-1)
    assert goal is not None and goal[1] < -0.25, goal
    # Fully known free map => nothing to explore.
    g[:] = FREE
    assert pick_frontier(g, res, (-2.0, -2.5), (0, -1), own_side=-1) is None
    # Blacklisting the only frontier area leaves nothing nearby.
    g2 = np.full((h, w), UNKNOWN, dtype=np.int8)
    g2[10:25, 5:20] = FREE
    first = pick_frontier(g2, res, (-2.0, -2.5), (-1.0, -0.8), own_side=-1)
    second = pick_frontier(g2, res, (-2.0, -2.5), (-1.0, -0.8), own_side=-1, blacklist=[first])
    assert second != first
    # A frontier at the robot's own feet must be ignored (this looped the mission forever).
    near = pick_frontier(g2, res, (-2.0, -2.5), (goal[0] + 0.05, goal[1] + 0.05), own_side=-1,
                         min_size=1, min_robot_dist=10.0)
    assert near is None, near
    far_robot = (goal[0] + 1.5, goal[1])
    assert pick_frontier(g2, res, (-2.0, -2.5), far_robot, own_side=-1) is not None
    for _ in range(3):   # repeatedly picking + blacklisting must terminate
        p = pick_frontier(g2, res, (-2.0, -2.5), (-1.0, -0.8), own_side=-1)
        if p is None:
            break
    print("frontier ok -> first goal (%.2f, %.2f)" % goal)
