#!/usr/bin/env python3
"""Tests for cube selection and arena-wall clearance."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from cube_selector import cube_clear_of_walls, select_cube  # noqa: E402


ARENA = {
    "half_width_x": 1.5,
    "depth_per_side": 1.5,
    "wall_y": 0.0,
    "wall_thickness": 0.05,
}


class CubeWallClearanceTest(unittest.TestCase):
    def test_cube_touching_center_wall_is_not_pickable(self):
        cube = {"id": "center", "color": "red", "x": 0.0, "y": -0.04}
        self.assertFalse(cube_clear_of_walls(cube, ARENA, 0.03, 0.15))
        self.assertIsNone(select_cube([cube], (0.0, -0.8), -1, arena=ARENA))

    def test_cube_touching_outer_wall_is_not_pickable(self):
        cube = {"id": "outer", "color": "red", "x": 0.0, "y": -1.47}
        self.assertFalse(cube_clear_of_walls(cube, ARENA, 0.03, 0.15))
        self.assertIsNone(select_cube([cube], (0.0, -0.8), -1, arena=ARENA))

    def test_clear_cube_remains_pickable_for_either_side(self):
        south = {"id": "south", "color": "red", "x": -0.5, "y": -0.5}
        north = {"id": "north", "color": "red", "x": 0.5, "y": 0.5}
        self.assertEqual(select_cube([south], (0.0, -0.8), -1, arena=ARENA), south)
        self.assertEqual(select_cube([north], (0.0, 0.8), 1, arena=ARENA), north)

    def test_cube_with_wall_clearance_is_pickable(self):
        cube = {"id": "clearance", "color": "red", "x": 0.0, "y": -0.20}
        self.assertTrue(cube_clear_of_walls(cube, ARENA, 0.03, 0.15))


if __name__ == "__main__":
    unittest.main()
