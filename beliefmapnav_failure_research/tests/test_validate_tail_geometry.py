import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from validate_tail_geometry import measure_window, distance_query_indices


class ReplayedStopTailTests(unittest.TestCase):
    def test_forward_can_leave_on_last_step_and_turn_can_enter_earlier(self):
        steps = [("explore", 2, 10), ("explore", 2, 11), ("explore", 1, 12)]
        poses = np.array([[.1, 0, 0], [.08, 0, 0], [.08, 0, 0], [.20, 0, 0]])
        result = measure_window(steps, poses, lambda p: float(p[0]), .1, distance_query_indices(poses))
        self.assertEqual(result["suffix_length"], 2)
        self.assertEqual(result["preceding_step"]["policy_step"], 0)
        self.assertAlmostEqual(result["preceding_step"]["replay_base_displacement_m"], .02)
        self.assertEqual([r["stdout_lf_line"] for r in result["replay_suffix"]], [11, 12])
        self.assertEqual(result["replay_suffix"][-1]["replay_post_distance_m"], .20)

    def test_unknown_boundary_censors_extent(self):
        steps = [("explore", 1, 1), ("navigate", 1, 2)]
        poses = np.array([[1., 0, 0], [0., 0, 0], [0., 0, 0]])
        result = measure_window(steps, poses, lambda p: None if p[0] else 0., .1, distance_query_indices(poses))
        self.assertIsNone(result["suffix_length"])
        self.assertEqual(result["suffix_lower_bound"], 1)

    def test_metric_uses_last_query_when_source_crosses_threshold_by_subtolerance(self):
        poses = np.array([[.10004, 0, 0], [.09998, 0, 0], [.09989, 0, 0], [.09989, 0, 0]])
        steps = [("explore", 2, i+1) for i in range(3)]
        q = distance_query_indices(poses)
        self.assertEqual(q, [0, 0, 2, 2])
        result = measure_window(steps, poses, lambda p: float(p[0]), .1, q)
        self.assertEqual(result["suffix_length"], 1)


if __name__ == "__main__":
    unittest.main()
