"""Check which past decision distances follow from the final delta and camera-only actions."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_stop_tail import examine


def tail_for(actions):
    last = len(actions) - 1
    metrics = dict(distance_to_goal=0.125, distance_to_goal_reward=-0.09375)
    row = dict(episode_uid="S:0", action_print_count=len(actions), last_policy_step=last,
               success=0, target_category="chair", stdout_path="stdout.log", stdout_stats_line=50,
               metrics_json=json.dumps(metrics))
    window = dict(policy_step=last, pre_action_distance_m=0.03125, post_action_distance_m=0.125,
                  distance_to_goal_reward=-0.09375, final_mode="explore", action=actions[-1])
    steps = [(i, "explore", action, 20 + i) for i, action in enumerate(actions)]
    return examine(row, window, steps, 0.1)


class TailTests(unittest.TestCase):
    def test_filtered_turn_limits_log_only_claim(self):
        result = tail_for([1, 2, 4, 3, 5, 1])
        self.assertEqual(result["first_proven_policy_step"], 4)
        self.assertEqual(result["consecutive_legal_stop_decisions_lower_bound"], 2)
        self.assertEqual(result["blocking_previous_possible_move_step"], 3)
        self.assertEqual(result["blocking_previous_possible_move_action"], 3)
        self.assertEqual(result["candidate_first_policy_step"], 1)
        self.assertEqual(result["candidate_consecutive_decisions_if_turn_distance_unchanged"], 5)
        self.assertEqual(len(json.loads(result["candidate_action_rows"])), 5)

    def test_only_camera_before_last_moving_action(self):
        result = tail_for([4, 5, 1])
        self.assertEqual(result["first_proven_policy_step"], 0)
        self.assertEqual(result["consecutive_legal_stop_decisions_lower_bound"], 3)
        self.assertEqual(result["candidate_consecutive_decisions_if_turn_distance_unchanged"], 3)
        self.assertEqual(result["blocking_previous_possible_move_step"], "")


if __name__ == "__main__":
    unittest.main()
