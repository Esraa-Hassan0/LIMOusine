#!/usr/bin/env python3
"""Tests for cube selection, arena-wall clearance, wall approach, and transfer expiry."""
import math
import os
import sys
import unittest

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from cube_selector import (  # noqa: E402
    POINTS,
    cube_approach_candidates,
    cube_clear_of_walls,
    cube_score,
    select_cube,
    update_transferred,
)


ARENA = {
    "half_width_x": 1.5,
    "depth_per_side": 1.5,
    "wall_y": 0.0,
    "wall_thickness": 0.05,
}


class CubeWallClearanceTest(unittest.TestCase):
    def test_cube_touching_center_wall_is_not_pickable(self):
        cube = {"id": "center", "color": "red", "x": 0.0, "y": -0.04}
        self.assertFalse(cube_clear_of_walls(cube, ARENA, 0.03, 0.01))
        self.assertIsNone(select_cube([cube], (0.0, -0.8), -1, arena=ARENA))

    def test_cube_touching_outer_wall_is_not_pickable(self):
        cube = {"id": "outer", "color": "red", "x": 0.0, "y": -1.47}
        self.assertFalse(cube_clear_of_walls(cube, ARENA, 0.03, 0.01))
        self.assertIsNone(select_cube([cube], (0.0, -0.8), -1, arena=ARENA))

    def test_clear_cube_remains_pickable_for_either_side(self):
        south = {"id": "south", "color": "red", "x": -0.5, "y": -0.5}
        north = {"id": "north", "color": "red", "x": 0.5, "y": 0.5}
        self.assertEqual(select_cube([south], (0.0, -0.8), -1, arena=ARENA), south)
        self.assertEqual(select_cube([north], (0.0, 0.8), 1, arena=ARENA), north)

    def test_cube_with_wall_clearance_is_pickable(self):
        cube = {"id": "clearance", "color": "red", "x": 0.0, "y": -0.20}
        self.assertTrue(cube_clear_of_walls(cube, ARENA, 0.03, 0.01))

    def test_cubes_within_0_1m_of_central_wall_are_pickable_on_both_sides(self):
        south_near = {"id": "c_south", "color": "red", "x": 0.2, "y": -0.08}
        north_near = {"id": "c_north", "color": "blue", "x": -0.3, "y": 0.07}
        south_tight = {"id": "c_tight", "color": "green", "x": 0.0, "y": -0.055}
        self.assertEqual(select_cube([south_near], (0.0, -0.8), -1, arena=ARENA), south_near)
        self.assertEqual(select_cube([north_near], (0.0, 0.8), 1, arena=ARENA), north_near)
        self.assertEqual(select_cube([south_tight], (0.0, -0.8), -1, arena=ARENA), south_tight)

    def test_wall_adjacent_approach_faces_wall_from_interior(self):
        cands, wall_yaw = cube_approach_candidates(
            {"id": "c1", "color": "red", "x": 0.0, "y": -0.08},
            (-0.8, -0.3), ARENA, own_side=-1, standoff=0.30,
        )
        self.assertIsNotNone(wall_yaw)
        self.assertAlmostEqual(wall_yaw, math.pi / 2, places=6)
        self.assertTrue(all(cy <= -0.22 for _, cy in cands))
        self.assertAlmostEqual(cands[0][0], 0.0, places=6)
        self.assertAlmostEqual(cands[0][1], -0.42, places=6)

        cands_n, wall_yaw_n = cube_approach_candidates(
            {"id": "c2", "color": "blue", "x": 0.0, "y": 0.08},
            (0.8, 0.3), ARENA, own_side=1, standoff=0.30,
        )
        self.assertAlmostEqual(wall_yaw_n, -math.pi / 2, places=6)
        self.assertTrue(all(cy >= 0.22 for _, cy in cands_n))

        _, open_yaw = cube_approach_candidates(
            {"id": "c3", "color": "green", "x": 0.0, "y": -0.70},
            (-0.5, -0.70), ARENA, own_side=-1, standoff=0.30,
        )
        self.assertIsNone(open_yaw)

    def test_transferred_expires_only_after_absence_from_own_side(self):
        transferred = {"cube_r1"}
        absent_since = {}
        # Stale detector track still on own side keeps it suppressed.
        update_transferred(transferred, absent_since, {"cube_r1"}, now=10.0)
        self.assertIn("cube_r1", transferred)
        # Disappears immediately in oracle (or after detector timeout): expires after 2 s.
        update_transferred(transferred, absent_since, set(), now=11.0)
        self.assertIn("cube_r1", transferred)
        update_transferred(transferred, absent_since, set(), now=13.5)
        self.assertNotIn("cube_r1", transferred)

    def test_select_cube_hysteresis_prefers_current_target(self):
        a = {"id": "c_a", "color": "blue", "x": 1.0, "y": -0.4}
        b = {"id": "c_b", "color": "blue", "x": 1.0, "y": -1.2}
        robot_slightly_closer_to_b = (1.0, -0.82)
        # Without preference, slightly closer b wins.
        self.assertEqual(select_cube([a, b], robot_slightly_closer_to_b, -1, arena=ARENA), b)
        # With hysteresis, prefer_id=c_a stays stable despite tiny score difference.
        self.assertEqual(
            select_cube([a, b], robot_slightly_closer_to_b, -1, arena=ARENA, prefer_id="c_a"),
            a,
        )
        # Much closer same-color cube overrides prefer_id instead of driving past b to reach a.
        self.assertEqual(
            select_cube([a, b], (1.0, -1.05), -1, arena=ARENA, prefer_id="c_a"),
            b,
        )
        # Higher-value close red cube still overrides blue prefer_id cleanly.
        red_close = {"id": "c_red", "color": "red", "x": 1.0, "y": -0.8}
        self.assertEqual(
            select_cube([a, red_close], robot_slightly_closer_to_b, -1, arena=ARENA, prefer_id="c_a"),
            red_close,
        )
        # Hysteresis turns off once prefer_id has a recorded grasp failure.
        self.assertEqual(
            select_cube(
                [a, b], robot_slightly_closer_to_b, -1, arena=ARENA,
                failures={"c_a": 1}, prefer_id="c_a",
            ),
            b,
        )

    def test_maximum_penalty_cube_always_wins_across_tiers(self):
        robot = (-1.40, -0.10)
        # Distant higher-penalty cube hugs an obstacle (clearance=0.05 m), while
        # lower-penalty cube is right next to the robot in open space (~0.05 m away).
        cases = [
            ("red", "blue"),
            ("blue", "green"),
            ("green", "yellow"),
            ("red", "yellow"),
        ]
        obstacles = [(1.30, -1.35, 0.05)]  # 0.05 m clearance from (1.35, -1.40)
        for hi_color, lo_color in cases:
            hi = {"id": "hi_" + hi_color, "color": hi_color, "x": 1.35, "y": -1.40}
            lo = {"id": "lo_" + lo_color, "color": lo_color, "x": -1.35, "y": -0.10}
            self.assertEqual(
                select_cube(
                    [lo, hi], robot, -1, obstacles=obstacles, arena=ARENA,
                    prefer_id=lo["id"],
                ),
                hi,
                f"{hi_color} should beat adjacent {lo_color}",
            )

    def test_arena_collection_order_selects_max_penalty_first(self):
        cfg_path = os.path.join(os.path.dirname(__file__), "..", "config", "arena.yaml")
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        obs = [
            (o["x"], o["y"], o["size"][0] if o["shape"] == "cylinder" else max(o["size"]) / 2)
            for o in cfg["obstacles"]
        ]
        remaining = [
            {"id": c["name"], "color": c["color"], "x": c["x"], "y": c["y"]}
            for c in cfg["cubes"]
            if c["y"] < 0
        ]
        robot_xy = (cfg["robot_spawn"]["x"], cfg["robot_spawn"]["y"])
        collected_points = []
        while remaining:
            pick = select_cube(
                remaining,
                robot_xy,
                cfg["own_side"],
                obstacles=obs,
                arena=cfg["arena"],
                cube_size=cfg["cube_size"],
                min_wall_clearance=cfg["cube_wall_clearance"],
                risk_dist=cfg["inflation_penalty_dist"],
                points=cfg["cube_points"],
            )
            self.assertIsNotNone(pick)
            collected_points.append(POINTS[pick["color"]])
            remaining.remove(pick)
            robot_xy = (pick["x"], -cfg["wall_standoff"])
        self.assertEqual(collected_points, [5, 5, 3, 3, 2, 2, 1, 1])

    def test_intra_tier_cost_optimization_and_failure_backoff(self):
        robot = (0.0, -0.8)
        r_clear = {"id": "r_clear", "color": "red", "x": 0.6, "y": -0.8}
        r_risky = {"id": "r_risky", "color": "red", "x": -0.6, "y": -0.8}
        obstacles = [(-0.6, -0.7, 0.05)]  # 0.05 m clearance to r_risky
        # Equal distance, same penalty: obstacle-clear cube beats obstacle-hugging cube.
        self.assertEqual(
            select_cube([r_risky, r_clear], robot, -1, obstacles=obstacles, arena=ARENA),
            r_clear,
        )
        # Failure backoff prefers unfailed same-tier cube over failed one even if closer.
        r_near = {"id": "r_near", "color": "red", "x": 0.1, "y": -0.8}
        r_far = {"id": "r_far", "color": "red", "x": -1.2, "y": -1.2}
        self.assertEqual(
            select_cube([r_near, r_far], robot, -1, failures={"r_near": 1}, arena=ARENA),
            r_far,
        )
        self.assertGreater(
            cube_score(r_far, robot, (), {}),
            cube_score(r_near, robot, (), {"r_near": 1}),
        )
        # Once all red cubes exhaust max_failures, selector moves to the next penalty tier.
        blue = {"id": "b1", "color": "blue", "x": 0.5, "y": -0.5}
        self.assertEqual(
            select_cube(
                [r_near, blue], robot, -1,
                failures={"r_near": 3}, max_failures=3, arena=ARENA,
            ),
            blue,
        )

    def test_path_cost_prefers_open_route_over_closer_detour(self):
        robot = (0.0, -0.8)
        r_close_blocked = {"id": "r_close", "color": "red", "x": 0.4, "y": -0.8}
        r_open = {"id": "r_open", "color": "red", "x": -0.9, "y": -0.8}
        self.assertEqual(
            select_cube(
                [r_close_blocked, r_open],
                robot,
                -1,
                arena=ARENA,
                path_costs={"r_close": 2.40, "r_open": 1.10},
            ),
            r_open,
        )
        self.assertEqual(
            select_cube(
                [r_close_blocked, r_open],
                robot,
                -1,
                arena=ARENA,
                path_costs={"r_close": 12.0, "r_open": 1.10},
            ),
            r_open,
        )

    def test_crowding_prefers_isolated_same_tier_cube(self):
        robot = (0.0, -0.8)
        r_isolated = {"id": "r_iso", "color": "red", "x": 0.6, "y": -0.8}
        r_crowded = {"id": "r_crowd", "color": "red", "x": -0.6, "y": -0.8}
        neighbor = {"id": "g_neighbor", "color": "green", "x": -0.63, "y": -0.8}
        self.assertEqual(
            select_cube([r_crowded, r_isolated, neighbor], robot, -1, arena=ARENA),
            r_isolated,
        )

    def test_nav_failures_switch_within_tier_without_excluding_red(self):
        robot = (0.0, -0.8)
        r1 = {"id": "r1", "color": "red", "x": 0.3, "y": -0.8}
        r2 = {"id": "r2", "color": "red", "x": -0.9, "y": -0.8}
        blue = {"id": "b1", "color": "blue", "x": 0.05, "y": -0.8}
        # Single nav stall switches immediately to another unfailed red cube.
        self.assertEqual(
            select_cube([r1, r2, blue], robot, -1, arena=ARENA, nav_failures={"r1": 1}, prefer_id="r1"),
            r2,
        )
        # Even after repeated nav stalls, red is never permanently abandoned for blue.
        self.assertEqual(
            select_cube([r1, blue], robot, -1, arena=ARENA, nav_failures={"r1": 5}, max_failures=3),
            r1,
        )


if __name__ == "__main__":
    unittest.main()
