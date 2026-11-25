"""Obstacles from the live SLAM map (pure numpy, no ROS).

The mission used to read obstacle positions from config/arena.yaml, which is a shortcut: it
cannot notice an obstacle that moved or was added. This extracts them from the occupancy grid
gmapping publishes, so the cube-risk term in cube_selector follows the real arena.

Method: occupied cells -> drop everything within `border` of the arena boundary (the
boundary walls are occupied cells too, and are not "obstacles" for cube-risk purposes) ->
drop speckle (clusters smaller than `min_cells` 8-connected cells) -> every remaining cell
becomes a small circle (x, y, resolution/2). cube_selector measures a cube's clearance to the
nearest such circle, so using the real occupied cells beats guessing one circle per obstacle:
the lidar only sees the faces of an obstacle that point at it, so a fitted circle would sit on
the wrong side of it.

Limits: obstacle cells closer than `border` to a boundary wall are dropped with the wall; the
map frame is assumed to coincide with the arena frame of config/arena.yaml (true in the
simulator, where odom/map start from the world frame; on the real robot give the map-origin
offset, as for the virtual wall).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frontier import cluster_frontiers


def obstacle_circles(grid, resolution, origin_xy, bounds, border=0.15, occ_thresh=65,
                     min_cells=3):
    """grid: 2-D array in OccupancyGrid units (100 occupied, 0 free, -1 unknown).
    bounds: (xmin, xmax, ymin, ymax) of the arena. Returns [(x, y, radius), ...]."""
    ox, oy = origin_xy
    h, w = grid.shape
    xs = ox + (np.arange(w) + 0.5) * resolution
    ys = oy + (np.arange(h) + 0.5) * resolution
    xmin, xmax, ymin, ymax = bounds
    inner_x = (xs > xmin + border) & (xs < xmax - border)
    inner_y = (ys > ymin + border) & (ys < ymax - border)
    occ = (grid >= occ_thresh) & inner_y[:, None] & inner_x[None, :]
    circles = []
    for comp in cluster_frontiers(occ, min_cells):
        for r, c in comp:
            circles.append((float(xs[c]), float(ys[r]), resolution / 2.0))
    return circles


if __name__ == "__main__":
    import math
    from cube_selector import dist_to_nearest_obstacle, select_cube

    res, W, H = 0.05, 80, 100                  # 4 m x 5 m, origin (-2, -2.5)
    org = (-2.0, -2.5)
    g = np.zeros((H, W), dtype=np.int16)
    g[0, :] = g[-1, :] = 100                   # boundary walls, as the lidar maps them
    g[:, 0] = g[:, -1] = 100
    def cell(x, y):
        return int((y - org[1]) / res), int((x - org[0]) / res)
    for x in np.arange(-0.45, -0.14, res):     # a 0.30 x 0.20 box at (-0.3, -1.4): lidar saw 2 faces
        g[cell(x, -1.5)] = 100
    for y in np.arange(-1.5, -1.29, res):
        g[cell(-0.45, y)] = 100
    g[cell(1.0, -1.0)] = 100                   # a single-cell speckle (sensor noise)
    bounds = (-2.0, 2.0, -2.5, 2.5)

    circles = obstacle_circles(g, res, org, bounds)
    assert circles, "box not found"
    assert all(-0.6 < x < -0.1 and -1.6 < y < -1.2 for x, y, _ in circles), circles[:3]  # only the box
    assert not any(abs(x - 1.0) < 0.1 and abs(y + 1.0) < 0.1 for x, y, _ in circles)    # speckle gone
    assert not any(abs(x) > 1.8 or abs(y) > 2.3 for x, y, _ in circles)                 # walls gone

    # clearance of a cube 0.15 m below the box face vs a cube in the open
    near = {"id": "n", "color": "red", "x": -0.3, "y": -1.65}
    open_ = {"id": "o", "color": "red", "x": 1.2, "y": -0.3}
    assert abs(dist_to_nearest_obstacle(near, circles) - (0.15 - res / 2)) < 0.03
    assert dist_to_nearest_obstacle(open_, circles) > 1.0
    # empty map -> no obstacles -> infinite clearance, selection still works
    assert obstacle_circles(np.zeros((H, W), dtype=np.int16), res, org, bounds) == []
    # the risk term now reacts to the MAP: a near-box red loses to an equally valuable open red
    # when the robot is equidistant, which it would not with no obstacles known
    robot = (0.45, -1.0)                       # equidistant (0.9 m) from both
    near2 = {"id": "n", "color": "red", "x": -0.3, "y": -1.65}
    open2 = {"id": "o", "color": "red", "x": 0.45, "y": -1.9}
    pick = select_cube([near2, open2], robot, own_side=-1, obstacles=circles)
    assert pick["id"] == "o", pick
    print("map_obstacles ok: %d circles, nearest-cube clearance %.2f m" %
          (len(circles), dist_to_nearest_obstacle(near, circles)))
