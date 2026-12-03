import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_terminal_goal_geometry import implied_aim_xz, spatial_summary


class TerminalGoalGeometryTest(unittest.TestCase):
    def test_habitat_forward_left_and_right(self):
        base = np.array([10., 0., 20.])
        for yaw, theta, expected in (
                (0., 0., [10., 18.]), (0., math.pi/2, [8., 20.]),
                (0., -math.pi/2, [12., 20.]), (math.pi/2, 0., [8., 20.]),
                (math.pi/2, math.pi/2, [10., 22.])):
            with self.subTest(yaw=yaw, theta=theta):
                np.testing.assert_allclose(implied_aim_xz(base, yaw, 2., theta), expected)

    def test_bound_applies_to_nearest_of_all_points_regardless_of_bearing(self):
        body = np.array([0., 3., 0.])
        objects = [[0., 7., -4.], [5., 3., 0.]]
        for angle in np.linspace(-math.pi, math.pi, 31):
            aim = implied_aim_xz(body, .3, 1., angle)
            res = spatial_summary(body, aim, 1., objects, [4, 8])
            self.assertAlmostEqual(res["aim_nearest_xz_lower_bound_m"], 3.)
            self.assertAlmostEqual(res["aim_nearest_xz_upper_bound_m"], 5.)
            self.assertLessEqual(3.-1e-10, res["aim_nearest_xz_m"])
            self.assertLessEqual(res["aim_nearest_xz_m"], 5.+1e-10)
        self.assertIsNone(spatial_summary(body, np.zeros(2), 1., [], []))


if __name__ == "__main__":
    unittest.main()
