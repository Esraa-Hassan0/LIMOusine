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
                  wall_margin=0.25, min_size=5, blacklist=(), blacklist_radius=0.4):
    """Return (x, y) world goal for the best frontier, or None if fully explored.

    Goals are restricted to our side of the wall (minus a margin) because the
    robot may not cross it, and skip blacklisted spots (previous failed goals).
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
        score = len(comp) * resolution / (1.0 + dist)  # big and close wins
        if score > best_score:
            best, best_score = (x, y), score
    return best


if __name__ == "__main__":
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
    print("frontier ok -> first goal (%.2f, %.2f)" % goal)
