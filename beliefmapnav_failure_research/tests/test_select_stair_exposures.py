import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from select_stair_exposures import validate_window


class FirstStairExposureTests(unittest.TestCase):
    def setUp(self):
        self.lines = [b"have the target object? True", b"Step: 0 | Mode: explore | Action: 1",
                      b"Step: 1 | Mode: get_close_to_stair | Action: 2", b"have the target object? True",
                      b"have the target object? False", b"Step: 2 | Mode: get_close_to_stair | Action: 1",
                      b"episode_stats: {}"]
        self.row = dict(stdout_path="stdout.log", stdout_start_line="41", stdout_stats_line="47",
                        action_print_count="3", metrics_json=json.dumps(dict(distance_to_goal=.8, distance_to_goal_reward=.1)),
                        episode_uid="S:0", scene_id="S", target_category="sofa", success="0")
        self.screen = dict(map_positive_stair_approach_steps="1", stair_approach_steps="2", actions="3",
                           final_action="1", final_mode="get_close_to_stair", first_overlap_marker_line="44",
                           first_overlap_action_line="46")

    def test_tracks_first_positive_in_same_action_cycle_and_preserves_contradictory_prints(self):
        r = validate_window(self.row, self.screen, enumerate(self.lines, 41))
        self.assertEqual(r["center_step"], 2)
        self.assertEqual(r["first_cycle_false_map_print_count"], 1)
        self.assertEqual(r["first_cycle_last_printed_map_answer"], "False")

    def test_rejects_marker_from_another_cycle(self):
        screen = dict(self.screen, first_overlap_marker_line="41")
        with self.assertRaisesRegex(ValueError, "disagree"):
            validate_window(self.row, screen, enumerate(self.lines, 41))


if __name__ == "__main__":
    unittest.main()
