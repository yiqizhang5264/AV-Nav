import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import audit_module_events as audit


def fixture():
    lines = [
        b"update the object map", b"Step: 0 | Mode: initialize | Action: 2",
        b"Reach_stair_centroid: True", b"update the object map",
        b"update the object map", b"have the target object? True",
        b"invalid navigation goal, explore", b"Step: 1 | Mode: explore | Action: 1",
        b"Suppressed cyclic frontier.", b"Might stop, change to move forward.",
        b"Step: 2 | Mode: get_close_to_stair | Action: 1",
        b"Reach_stair_centroid: False", b"episode_stats: {'success': 0.0}",
    ]
    row = dict(episode_uid="u", stdout_path="log", scene_id="s", target_category="chair", success="0",
               failure_reason="terminal", stdout_stats_line=13, action_print_count=3,
               metrics_json=json.dumps({"success":0.0}), policy_sha256="unknown", policy_sha256_basis="unknown",
               policy_sha256_inferred="historical", policy_sha256_inference_basis="backup")
    rep = dict(actions_sha256=hashlib.sha256(bytes([2,1,1])).hexdigest(), status="aligned",
               cached_distance_trace_m=[3,0.5,0.4,0.6], opportunities=dict(first_step=1,min_pre_step=2,min_pre_m=0.4,
                   boundaries=[dict(first_action=1,first_mode="explore",first_stdout_lf=8)]))
    return row, rep, list(enumerate(lines,1))


class ModuleEventsTests(unittest.TestCase):
    def test_cycle_assignment_and_map_queries(self):
        src,r,lines=fixture()
        cycles,tail=audit.read_steps(src,r,lines)
        self.assertEqual(tail,[])
        self.assertEqual(cycles[0]["events"][-1],dict(event="stair_centroid_post",lf=3,value=True))
        self.assertNotIn("stair_centroid_post",audit.flags(cycles[1]))
        self.assertNotIn("map_post_false",audit.flags(cycles[0]))
        self.assertNotIn("write_returned",audit.flags(cycles[0]))
        self.assertTrue({"write_returned","normal_marker_without_postcheck","source_located_reset_branch",
                         "map_true_and_explore"} <= audit.flags(cycles[1]))
        self.assertIn("explore_inner_branch_under_other_mode",audit.flags(cycles[2]))
        self.assertNotIn("frontier_terminal_message",audit.flags(cycles[2]))
        self.assertEqual(cycles[2]["events"][-1],dict(event="stair_centroid_post",lf=12,value=False))

    def test_anchoring_prior_and_step_counts(self):
        src,r,lines=fixture()
        cycles,tail=audit.read_steps(src,r,lines)
        info,win=audit.summarize(src,r,None,cycles,tail,1)
        self.assertEqual((win["anchor_kind"],win["anchor_step"],win["anchor_action_lf"]),("first_opportunity",1,8))
        self.assertEqual(win["latest_event_strictly_before_anchor"]["normal_mask_before_offset_gate"],[0,1])
        self.assertNotIn("map_post_true",win["latest_event_strictly_before_anchor"])
        self.assertEqual(info["event_occurrences"]["normal_mask_before_offset_gate"],3)
        self.assertEqual(info["signal_steps"]["through_anchor"]["normal_mask_before_offset_gate"],2)
        self.assertEqual(info["policy_sha256"],"historical")
        r["opportunities"]["first_step"]=None
        _,win=audit.summarize(src,r,None,cycles,tail,0)
        self.assertEqual((win["anchor_kind"],win["anchor_step"]),("closest_approach",2))
        _,win=audit.summarize(src,r,dict(center_step=0,first_window_step=0,last_window_step=1),cycles,tail,0)
        self.assertEqual((win["anchor_kind"],win["latest_event_strictly_before_anchor"]),("selected_window",{}))

    def test_digest_metric_and_replay_boundary_disagreement(self):
        src,r,lines=fixture()
        cycles,tail=audit.read_steps(src,r,lines)
        r["opportunities"]["boundaries"][0]["first_stdout_lf"]=9
        with self.assertRaises(ValueError):
            audit.summarize(src,r,None,cycles,tail,1)
        with self.assertRaises(ValueError):
            audit.read_steps(dict(src,metrics_json='{"success":1}'),r,lines)
        with self.assertRaises(ValueError):
            audit.read_steps(src,dict(r,actions_sha256="wrong"),lines)


if __name__ == "__main__":
    unittest.main()
