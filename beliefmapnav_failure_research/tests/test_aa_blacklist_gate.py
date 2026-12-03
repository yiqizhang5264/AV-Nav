import hashlib
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_aa_blacklist_gate as gate


HEADER = dict(uid="scene:1", schema=1, source_sha256=gate.DIGESTS)


def decision(t, kind, x=0., *, floor=1, rgb=None, trusted=100, attempts=0):
    source = t + 1
    xy = [x, 0.]
    if rgb is None:
        rgb = hashlib.sha256(str(t).encode()).hexdigest()
    best = dict(source_ids=[source], z_range=[.5, .5])
    events = [
        dict(kind="mask", source=source, camera=0, label="chair", score=.8),
        dict(kind="append", source=source, before=0, after=100, trusted=trusted),
        dict(kind="lookup", goal=xy, source=best, class_points=100, floor=floor),
        dict(kind=kind, goal=xy, best=best, before=100, counter=0, attempts=attempts),
        dict(kind="reset_done"),
    ]
    view = dict(camera=0, floor=floor, camera_xyz=[0, 0, 0], rgb_sha256=rgb)
    return dict(t=t, events=events, views=[view], xy=[0,0], mode_before="explore",
                goal_after=None, action=1, mode="explore")


class BlacklistGateTests(unittest.TestCase):
    def test_two_new_distinct_frames_share_anchor_and_stable_coordinate(self):
        rows = [decision(0, "near_limit"), decision(1, "blacklist_hit", .95),
                decision(2, "blacklist_hit", 1.0), decision(3, "blacklist_hit", 1.08, attempts=81)]
        report = gate.analyse(HEADER, rows)
        self.assertEqual(report["first_eligible_step"], 2)
        self.assertEqual(report["later_eligible_steps_on_unchanged_baseline"], [3])
        rec = report["records"][1]
        self.assertEqual(rec["prior_actions_sha256"], hashlib.sha256(bytes([1,1])).hexdigest())
        self.assertEqual(rec["witness"]["t"], 1)
        self.assertEqual(rec["witness"]["camera_translation_m"], 0)
        self.assertTrue(rec["native_caps_definitely_pass"])
        self.assertTrue(rec["reset_memory_known"])
        self.assertEqual(rec["previous_reset_t"], 1)
        self.assertFalse(report["records"][2]["native_caps_definitely_pass"])

    def test_accepted_lookup_between_hits_can_hide_last_goal(self):
        keep = decision(2, "blacklist_hit")
        keep["events"] = keep["events"][:3]
        rows = [decision(0, "near_limit"), decision(1, "blacklist_hit"), keep, decision(3, "blacklist_hit")]
        report = gate.analyse(HEADER, rows)
        self.assertEqual(report["first_eligible_step"], 3)
        self.assertFalse(report["records"][-1]["reset_memory_known"])
        self.assertIn("missing", gate.compare_first_gate(report, (None,None))["status"])

    def test_reused_rgb_wrong_floor_untrusted_and_far_proposals(self):
        rows = [decision(0, "near_limit"), decision(1, "blacklist_hit", rgb="a"*64),
                decision(2, "blacklist_hit", rgb="a"*64), decision(3, "blacklist_hit", floor=2),
                decision(4, "blacklist_hit", trusted=99), decision(5, "blacklist_hit", .7)]
        report = gate.analyse(HEADER, rows)
        self.assertIsNone(report["first_eligible_step"])
        self.assertEqual(report["eligibility_counts"],
                         dict(no_qualifying_observed_prior_support=3, anchor_floor_differs=1,
                              new_write_not_wholly_trusted=1))

    def test_overlap_crosses_floor_and_threshold_uncertainty(self):
        rows = [decision(0, "near_limit"), decision(1, "blacklist_hit"),
                decision(2, "blacklist_hit", .2), decision(3, "blacklist_hit", 2.0),
                decision(4, "attempt_limit", 3.1, floor=2), decision(5, "blacklist_hit", 1.6)]
        eligible = [v["eligibility"] for v in gate.analyse(HEADER, rows)["records"]]
        self.assertEqual(eligible, ["no_qualifying_observed_prior_support",
                                    "support_distance_rounding_ambiguity",
                                    "blacklist_radius_rounding_ambiguity",
                                    "multiple_matching_xy_blacklist_entries"])

    def test_missing_evidence_not_treated_as_negative_mask(self):
        a = decision(1, "blacklist_hit")
        a["views"][0].pop("rgb_sha256")
        b = decision(2, "blacklist_hit")
        b["events"].pop(1)
        c = decision(3, "blacklist_hit")
        c["events"][2]["source"]["source_ids"].append(2)
        rows = [decision(0, "near_limit"), a, b, c]
        self.assertEqual(gate.analyse(HEADER, rows)["eligibility_counts"],
                         dict(missing_source_rgb_digest=1, no_unique_current_source_write=1,
                              selected_point_has_multiple_sources=1))

    def test_unmatched_hit_and_truncated_clock_fail(self):
        with self.assertRaisesRegex(ValueError, "without a matching"):
            gate.analyse(HEADER, [decision(0, "blacklist_hit")])
        with self.assertRaisesRegex(ValueError, "clock"):
            gate.analyse(HEADER, [decision(0, "near_limit"), decision(2, "blacklist_hit")])


if __name__ == "__main__":
    unittest.main()
