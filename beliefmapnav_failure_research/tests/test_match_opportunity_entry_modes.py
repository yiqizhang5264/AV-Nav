import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import match_opportunity_entry_modes as audit


def example(uid, outcome, start, mode, attempt="a", category="chair"):
    common = dict(episode_uid=uid, scene_id="scene", target_category=category, stdout_path=attempt)
    master = dict(common, success=str(outcome), initial_geodesic_distance=start)
    op = dict(ever_inside=mode is not None, intervals=[[1,2]] if mode else [],
              boundaries=[dict(first_mode=mode)] if mode else [], first_step=1 if mode else None)
    return master, dict(common, success=outcome, status="aligned", opportunities=op)


class EntryModeMatchingTests(unittest.TestCase):
    def test_with_replacement_ties_common_support_and_inclusive_one_metre(self):
        cases = [
            example("f0",0,"10.0","navigate"), example("f1",0,"10.8","explore"),
            example("f2",0,"12.03","explore"), example("f3",0,"8.0","explore","x"),
            example("s1",1,"9.0","navigate"), example("s0",1,"11.0","explore"),
            example("s2",1,"10.0","explore",category="tv"), example("s3",1,"8.0",None,"x"),
        ]
        master,replay = map(list,zip(*cases))
        pairs, summary = audit.run(master,replay)
        self.assertEqual([r["success_uid"] for r in pairs], ["s0","s0","s0"])
        self.assertEqual(summary["unmatched_failures_without_eligible_control"],1)
        self.assertEqual(summary["primary"]["unique_controls"],1)
        self.assertEqual(summary["sensitivity_gap_at_most_one_m"]["pairs"],2)
        self.assertEqual(summary["primary"]["paired_contrasts"]["navigate"]["failure_only"],1)
        self.assertEqual(summary["primary"]["paired_contrasts"]["explore"]["success_control_only"],1)
        self.assertEqual(summary["primary"]["multiple_nearest_choices"],1)
        self.assertEqual(summary["ordered_pair_uid_sha256"],audit.run(master[::-1],replay[::-1])[1]["ordered_pair_uid_sha256"])

    def test_missing_trace_keeps_unknown_separate_from_no_opportunity(self):
        a,b = example("s:7",0,"3.0","explore")
        b.update(status="unknown_distance",opportunities=None)
        master,replay=example("s:6",1,"3.0",None)
        _, s = audit.run([a,master],[b,replay])
        self.assertEqual(s["eligibility_by_original_success"][0]["unknown"],1)
        self.assertEqual(s["eligible_failures"],0)
        self.assertEqual(s["eligibility_by_original_success"][1]["never"],1)
