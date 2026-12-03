import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import summarize_full_opportunities as audit


class FullOpportunitySummaryTests(unittest.TestCase):
    def test_original_executed_stop_can_differ_from_internal_flag(self):
        master = dict(episode_uid="s:1", scene_id="s", target_category="tv", success="1",
                      action_print_count="2", stdout_path="stdout.log", stdout_start_line="4",
                      stdout_stats_line="19", initial_geodesic_distance="3.08", failure_reason="did_not_fail",
                      policy_sha256="abc", policy_sha256_basis="suite_manifest",
                      metrics_json='{"distance_to_goal":0.04,"distance_to_goal_reward":0.0,"stop_called":false}')
        replay = dict(master, status="aligned", success=1, action_count=2, final_action=0,
                      stdout_start_line=4, stdout_stats_line=19,
                      opportunities={"intervals":[[1,1]], **audit.interval_metrics([[1,1]],2,True,True)})
        obs = dict(success="1", final_action="0", actions="2", stdout_path="stdout.log", stats_line="19",
                   terminal_env_distance_m="0.04", final_mode="explore")
        row = audit.episode_record(master, replay, obs, .1)
        self.assertEqual(row["termination_action"], "STOP")
        self.assertEqual(audit.details([row])["stopped_by_opportunity_ordinal"], {1:1,2:1,5:1,10:1})

    def test_noncontiguous_return_and_stop_ordinal_differ_from_elapsed_actions(self):
        r = audit.interval_metrics([[1,1],[4,6]], 7, True, True)
        self.assertEqual((r["window_count"],r["return_count"],r["stop_opportunity_ordinal"],
                          r["stop_window_ordinal"],r["first_opportunity_to_stop_steps"]),(2,1,4,2,5))
        self.assertTrue(r["exited_before_final_decision"])
        self.assertEqual(r["terminal_suffix"],3)

    def test_last_action_exit_and_post_only_entry(self):
        leave = audit.interval_metrics([[4,4]], 5, False,False)
        self.assertTrue(leave["exited_on_final_action"] and leave["final_pre_inside"])
        self.assertFalse(leave["exited_before_final_decision"])
        enter = audit.interval_metrics([], 5, False,True)
        self.assertFalse(enter["ever_inside"])
        self.assertTrue(enter["final_action_entry"])
        self.assertEqual(enter["window_count"],0)
        with self.assertRaisesRegex(ValueError,"adjacent"):
            audit.interval_metrics([[0,0],[1,1]],2,False,True)

    def test_unknowns_bound_the_denominator_using_attested_last_decision(self):
        unknown = dict(status="unaligned",logged_final_pre_inside=True,logged_final_post_inside=False)
        aligned = dict(audit.interval_metrics([], 5, False,True),status="aligned",action_count=5,
                       logged_final_pre_inside=False,logged_final_post_inside=True)
        summary = audit.group_summary([unknown,dict(unknown,logged_final_pre_inside=False),aligned])
        self.assertEqual(summary["all_ever_lower_count"], 1)
        self.assertEqual(summary["all_ever_upper_count"], 2)
        self.assertEqual(summary["first_entry_only_after_last_action"], 1)
        self.assertEqual(summary["complete_ever_fraction"],0)

    def test_prior_native_tail_disagreement_stops_analysis(self):
        row = dict(episode_uid="s:2", original_success=0, logged_final_pre_inside=True, action_count=5,
                   final_action=1, status="aligned", terminal_suffix=3)
        prior = {"s:2":{"policy_step":"4","action":"1"}}
        tails = {"s:2":{"status":"endpoint_checks_passed","window":{"suffix_length":4}}}
        with self.assertRaisesRegex(ValueError,"tail differs"):
            audit.cross_check([row],prior,tails)
