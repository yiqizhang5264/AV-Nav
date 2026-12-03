"""Check per-run evidence retention and fail on conflicting accepted observations."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import summarize_semantic_review as review


class SemanticReviewJoinTests(unittest.TestCase):
    def test_overlap_keeps_ambiguous_frame_unobserved(self):
        uid = "room:1"
        unknown = dict(run="isolated", episode_uid=uid, policy_step=5, semantic_presence="unknown",
                       target_pixels=None, goal_instance_pixels_json=None, image_pixels=None)
        known = dict(unknown, run="sparse", semantic_presence="present", target_pixels=3,
                     goal_instance_pixels_json='{"27":3}', image_pixels=320)
        groups = review.check_overlaps([unknown, known])
        self.assertEqual(groups[0]["accepted_runs"], ["sparse"])
        self.assertIsNone(unknown["target_pixels"])
        incompatible = dict(known, run="other", goal_instance_pixels_json='{"29":3}')
        with self.assertRaisesRegex(ValueError, "Conflicting accepted"):
            review.check_overlaps([known, incompatible])

    def test_adjacent_unread_frame_gets_actual_log_and_no_visual_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp)/"11.jpg"
            image.write_bytes(b"synthetic JPEG payload for digest matching")
            episode = dict(episode_uid="room:0", image_dir=tmp, stdout_path="stdout", stdout_start_line="80",
                           stdout_stats_line="100", scene_id="room", target_category="chair", success="0")
            events = [dict(event="map_has_target", value="False", stdout_line=89),
                      dict(event="chosen_action", mode="explore", value=1, stdout_line=90)]
            frame = dict(step=11, action=1, historical_semantics=None,
                         rgb=dict(source=str(image), sha256=review.digest(image), aligned=False,
                                  absolute_match_passed=True, wrong_step_indistinguishable=True,
                                  near_duplicate_archived_steps=[12], near_duplicate_replay_steps=[12],
                                  masked_errors={"mae":1,"p95":2}, best_wrong_minus_own_mae=0))
            record = dict(geometry={"aligned":True}, instance_mapping={"aligned":True})
            joined = review.joined_frame("repeat", record, frame, episode, events, {})
            self.assertEqual(joined["stdout_action_line"], 90)
            self.assertEqual(joined["map_has_target_prints_json"], '["False"]')
            self.assertIsNone(joined["target_appearance_A"])
            self.assertIsNone(joined["target_pixels"])
            frame["action"] = 2
            with self.assertRaisesRegex(ValueError, "log or image disagrees"):
                review.joined_frame("repeat", record, frame, episode, events, {})


if __name__ == "__main__":
    unittest.main()
