import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import replay_full_opportunities as replay


class FullOpportunityTests(unittest.TestCase):
    def test_revisited_coordinates_refresh_same_request_after_native_body_action(self):
        queries, sequence = [], []
        agent = SimpleNamespace()
        agent.x = 0.
        def act(action):
            sequence.append(("act", action))
            agent.x += {1:1., 2:0., 3:-1.}[action]
        def find_path(request):
            sequence.append(("query", float(request.requested_start[0])))
            queries.append(request)
            request.geodesic_distance = len(queries)
            return False
        agent.act = act
        agent.get_state = lambda: SimpleNamespace(position=[agent.x, 0, 0])
        sim = SimpleNamespace(get_agent=lambda i: agent, pathfinder=SimpleNamespace(find_path=find_path))
        poses, distances = replay.measure_motion(SimpleNamespace(MultiGoalShortestPath=SimpleNamespace),
                                                 sim, [1, 2, 3, 5, 0], [[2, 0, 0]])
        self.assertEqual(poses[:, 0].tolist(), [0, 1, 1, 0, 0, 0])
        self.assertEqual(distances, [1, 2, 2, 3, 3, 3])
        self.assertEqual(sequence, [("query", 0), ("act", 1), ("query", 1), ("act", 2),
                                    ("act", 3), ("query", 0)])
        self.assertEqual(len({id(request) for request in queries}), 1)
        self.assertEqual(queries[0].requested_ends.dtype, np.float32)

    def test_stop_ordinal_counts_all_in_range_decisions_across_visits(self):
        result = replay.opportunities([0.10, 0.09, 0.02, 0.11, 0.07, 0.07],
                                      [1, 2, 1, 1, 0], 0.10)
        self.assertEqual(result["intervals"], [[1, 2], [4, 4]])
        self.assertEqual(result["return_count"], 1)
        self.assertEqual(result["stop_window_ordinal"], 2)
        self.assertEqual(result["stop_opportunity_ordinal"], 3)
        self.assertEqual(result["terminal_suffix"], 1)
        self.assertEqual(result["longest_window"], 2)

    def test_final_pose_cannot_supply_another_decision(self):
        entered = replay.opportunities([.14, .09], [1], .1)
        self.assertFalse(entered["ever_inside"])
        self.assertEqual(entered["final_transition"], "outside_to_inside")
        self.assertIsNone(entered["stop_opportunity_ordinal"])
        left = replay.opportunities([.08, .08, .1], [2, 1], .1)
        self.assertEqual(left["terminal_suffix"], 2)
        self.assertFalse(left["stopped_inside"])
        self.assertFalse(left["final_post_inside"])
        missed = replay.opportunities([.04, .12, .12], [1, 0], .1)
        self.assertFalse(missed["stopped_inside"])
        self.assertEqual(missed["total_inside"], 1)

    def test_unknown_and_invalid_mid_episode_stop_do_not_get_counted(self):
        with self.assertRaises(ValueError):
            replay.opportunities([None, .06], [1], .1)
        with self.assertRaises(ValueError):
            replay.opportunities([.4, .4, .4], [0, 1], .1)

    def test_stream_drains_bad_episode_and_honours_gaps_and_stats(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root)/"stdout.log"
            file.write_text("ignored\nStep: 3 | Mode: x | Action: 0\nunused\nepisode_stats: {}\n"
                            "gap\nStep: 0 | Mode: explore | Action: 1\nStep: 1 | Mode: stop | Action: 0\n"
                            "episode_stats: {'success': 1}\n", encoding="utf-8")
            shared = dict(stdout_path=str(file), metrics_json='{"success":1}')
            a = dict(shared, stdout_start_line=2, stdout_stats_line=4, action_print_count=1)
            b = dict(shared, stdout_start_line=6, stdout_stats_line=8, action_print_count=2)
            rows = list(replay.grouped_steps([b, a]))
            self.assertIsNotNone(rows[0][2])
            self.assertEqual(rows[1], (b, [("explore", 1, 6), ("stop", 0, 7)], None))

    def test_historical_success_uses_issued_stop_not_policy_internal_flag(self):
        flat = {"habitat.task.measurements.success.success_distance": .1,
                "habitat.environment.max_episode_steps": 500}
        row = dict(provenance_path="sample/provenance.json", dataset_row_sha256="row",
                   metrics_json='{"distance_to_goal":0.02,"distance_to_goal_reward":0.0,"success":1,'
                                '"traveled_stairs":0,"stop_called":0}', initial_geodesic_distance="3.17")
        rec = dict(success=1)
        poses = np.asarray([[3., 0., 0.], [.02, 0., 0.], [.02, 0., 0.]])
        geo = ({}, Path("mesh"), "key", [(0, 1, poses[:1])], "dataset")
        engines = SimpleNamespace(get=lambda *args: SimpleNamespace(pathfinder=object()))
        with patch.object(replay, "run_config", return_value=({}, flat, {"extracted_block_sha256":"cfg"})), \
                patch.object(replay.geometry, "episode_geometry", return_value=geo), \
                patch.object(replay, "check_start", return_value=(0., 0.)), \
                patch.object(replay, "measure_motion", return_value=(poses, poses[:, 0].tolist())):
            replay.replay(None, engines, row, [("move", 1, 8), ("explore", 0, 9)], rec, .01)
        self.assertEqual(rec["status"], "aligned")
        self.assertEqual(rec["actions_sha256"], hashlib.sha256(bytes([1, 0])).hexdigest())
        self.assertEqual(rec["cached_distance_trace_m"], [3., .02, .02])
        self.assertEqual(rec["opportunities"]["stop_opportunity_ordinal"], 1)
        self.assertEqual(rec["opportunities"]["boundaries"][0]["first_stdout_lf"], 9)
        self.assertAlmostEqual(rec["start_info_delta_m"], -0.17)


if __name__ == "__main__":
    unittest.main()
