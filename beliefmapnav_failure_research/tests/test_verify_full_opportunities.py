import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from verify_full_opportunities import compare, decision_mask, expected_fields, path_efficiency, trace_decisions


class VerificationTests(unittest.TestCase):
    def test_numeric_trace_strict_boundary_and_invalid_aligned_distance(self):
        self.assertEqual(trace_decisions([.05, .1, .101, .01], 3, .1), [True, False, False])
        for invalid in (None, [.1], [None, .05], [-1., .05], [float("inf"), .05], [True, .05]):
            with self.assertRaises(ValueError):
                trace_decisions(invalid, 1, .1)

    def test_path_efficiency_contains_information_even_for_failures_with_progress(self):
        self.assertEqual(path_efficiency(4., 1., 8., 0), {"spl": 0., "soft_spl": .375})
        self.assertEqual(path_efficiency(4., 5., 2., 0), {"spl": 0., "soft_spl": 0.})
        self.assertEqual(path_efficiency(4., 0., 8., 1), {"spl": .5, "soft_spl": .5})

    def test_only_decisions_count_as_opportunities(self):
        # The final forward action enters; there is no further decision at the post-state.
        m = decision_mask(5, [[1, 1], [3, 3]])
        expected = expected_fields(m, stop=False, post_inside=True)
        self.assertEqual(expected["total_inside"], 2)
        self.assertEqual(expected["return_count"], 1)
        self.assertEqual(expected["terminal_suffix"], 0)
        self.assertEqual(expected["final_transition"], "outside_to_inside")
        self.assertIsNone(expected["stop_opportunity_ordinal"])
        with self.assertRaises(ValueError):
            decision_mask(5, [[4, 5]])
        with self.assertRaises(ValueError):
            decision_mask(5, [[0, 0], [1, 1]])

    def test_wrong_stop_rank_detected_against_independent_expansion(self):
        uid = "scene:1"
        metrics = dict(distance_to_goal=0.05, distance_to_goal_reward=0., traveled_stairs=False)
        i = dict(action_print_count=3, success=1, scene_id="scene", target_category="chair", stdout_path="stdout",
                 stdout_stats_line="8", metrics_json=json.dumps(metrics))
        hist = dict(success=1, actions=3, stdout_path="stdout", stats_line="8",
                    terminal_env_distance_m=0.05, final_action=0)
        o = expected_fields([True, False, True], True, True)
        o.update(intervals=[[0, 0], [2, 2]], min_pre_m=.04, min_pre_step=0, stop_opportunity_ordinal=1)
        result = dict(status="aligned", success=1, scene_id="scene", target_category="chair", action_count=3,
                      final_action=0, radius_m=0.1, logged_pre_m=0.05, logged_post_m=0.05, replay_pre_m=0.05,
                      replay_post_m=0.05, logged_traveled_stairs=False, replay_traveled_stairs=False,
                      replay_start_distance_m=0.04, cached_distance_trace_m=[.04, .1, .05, .05], opportunities=o)
        report = compare({uid: i}, {uid: result}, {uid: hist}, {}, [], {uid}, 0.1, 0.01)
        self.assertEqual([f["field"] for f in report["discrepancies"]], ["stop_opportunity_ordinal"])


if __name__ == "__main__":
    unittest.main()
