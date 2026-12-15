#!/usr/bin/env python3
"""Tests for cube selection, arena-wall clearance, wall approach, and transfer expiry."""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from cube_selector import (  # noqa: E402
    cube_approach_candidates,
    cube_clear_of_walls,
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


if __name__ == "__main__":
    unittest.main()
