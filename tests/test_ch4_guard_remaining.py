"""Offline checks for a version change between natural HM3Dv1 episodes."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ch4_guard_remaining as g


class HandoffPartition(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(episode_uid=u) for u in ("a:0", "a:1", "b:0", "c:0", "d:0")]
        self.prior = [dict(uid="old:0")]
        self.records = [dict(uid="a:0")]
        self.events = [
            dict(gpu=1, stage="running", uid="a:0", attempt=1),
            dict(gpu="1b", stage="running", uid="a:1", attempt=1),
            dict(gpu=1, stage="verified", uid="a:0"),
            dict(gpu=3, stage="running", uid="b:0", attempt=1),
            dict(gpu=3, stage="infrastructure_or_audit_error", uid="b:0", retry=True),
            dict(gpu=2, stage="waiting_resources"),
        ]
        self.older = {"old:0": 1, "d:0": 2}

    def test_only_unfinished_queue_and_eligible_retries_survive(self):
        pending, active, attempts = g.partition(
            self.rows, self.prior, self.records, self.events, self.older)
        self.assertEqual(pending, ["c:0", "d:0", "b:0"])
        self.assertEqual(active, {"1b": "a:1"})
        self.assertEqual(attempts, {"b:0": 1, "d:0": 2})

    def test_completed_in_flight_episode_never_redispatched(self):
        events = self.events + [dict(gpu="1b", stage="verified", uid="a:1")]
        records = self.records + [dict(uid="a:1")]
        pending, active, attempts = g.partition(
            self.rows, self.prior, records, events, self.older)
        self.assertFalse(active)
        self.assertNotIn("a:1", pending)
        self.assertNotIn("a:1", attempts)

    def test_no_duplicate_or_mismatched_receipts(self):
        for rows, prior, records in [
            (self.rows + self.rows[-1:], self.prior, self.records),
            (self.rows, self.prior * 2, self.records),
            (self.rows, self.prior, self.records * 2),
            (self.rows, self.prior, []),
            (self.rows, self.prior, [dict(uid="d:0")]),
            (self.rows, self.prior + self.records, self.records),
            (self.rows, self.prior + [dict(uid="a:1")], self.records),
            (self.rows, self.prior + [dict(uid="c:0")], self.records),
        ]:
            with self.subTest(rows=rows, prior=prior, records=records):
                with self.assertRaises(ValueError):
                    g.partition(rows, prior, records, self.events, self.older)

    def test_exhausted_or_ambiguous_attempt_cannot_enter_queue(self):
        with self.assertRaises(ValueError):
            g.partition(self.rows, self.prior, self.records, self.events, {"d:0": 3})
        events = self.events[:-2] + [dict(self.events[-2], retry=False)]
        with self.assertRaises(ValueError):
            g.partition(self.rows, self.prior, self.records, events, self.older)


class CumulativeMetrics(unittest.TestCase):
    def setUp(self):
        # The initial 92 are original failures. Only the next three are part
        # of the 1,908, and only the last two use the new policy.
        self.prior = [dict(uid=f"old:{i}", success=int(i < 40), spl=.5 if i < 40 else 0.)
                      for i in range(92)]
        self.prior.append(dict(uid="held:0", success=0, spl=0.))
        self.fresh = [dict(uid="new:0", success=1, spl=.75),
                      dict(uid="new:1", success=0, spl=0.)]
        self.lookup = {r["uid"]: dict(baseline_success=0, baseline_spl=0.)
                       for r in self.prior + self.fresh}
        self.lookup["held:0"] = dict(baseline_success=1, baseline_spl=.25)

    def test_per_episode_denominators_and_transitions(self):
        report = g.totals(self.prior, self.fresh, self.lookup)
        for key, count, wins, spl_sum, recovered, regressed in [
            ("overall", 95, 41, 20.75, 41, 1),
            ("since_92", 3, 1, .75, 1, 1),
            ("new_only", 2, 1, .75, 1, 0),
        ]:
            with self.subTest(key=key):
                group = report[key]
                self.assertEqual(group["verified"], count)
                self.assertEqual(group["success"], wins)
                self.assertAlmostEqual(group["sr"], wins / count)
                self.assertAlmostEqual(group["spl"], spl_sum / count)
                self.assertEqual(group["recovered"], recovered)
                self.assertEqual(group["regressed"], regressed)
                self.assertEqual(group["net"], recovered - regressed)

    def test_no_new_terminal_yet(self):
        report = g.totals(self.prior, [], self.lookup)
        self.assertEqual(report["overall"]["verified"], 93)
        self.assertEqual(report["since_92"]["verified"], 1)
        self.assertIsNone(report["new_only"]["sr"])
        self.assertIsNone(report["new_only"]["spl"])

    def test_bad_metrics_or_duplicate_across_versions(self):
        for extra in (self.prior[-1], self.fresh[0],
                      dict(uid="new:2", success=0, spl=.1)):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                g.totals(self.prior, self.fresh + [extra], self.lookup)
