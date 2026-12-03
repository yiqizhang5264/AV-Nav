from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from replay_invalidation_stop import contrast, trigger


class TerminalBranchTest(unittest.TestCase):
    def test_trigger_is_pre_action_and_ordered(self):
        count = dict(event="near_navigation_counter", value=21, lf=5)
        reset = dict(event="goal_invalidation", lf=6)
        row = dict(events=[count, reset], action_line=7)
        self.assertEqual(trigger(row), [5, 6])
        for wrong in ([dict(count, value=20), reset], [count, dict(reset, lf=7)],
                      [dict(count, lf=6), dict(reset, lf=5)], [reset]):
            self.assertIsNone(trigger(dict(row, events=wrong)))

    def test_full_denominator_and_conditional_stop(self):
        def outcome(s, spl, steps):
            return dict(success=s, spl=spl, steps=steps, path_m=steps/2)
        cases = [dict(original=outcome(0, 0, 10), stop=outcome(1, .5, 6)),
                 dict(original=outcome(1, .25, 20), stop=outcome(0, 0, 2))]
        totals = dict(episodes=20, success=10, spl=3)
        always, legal = (contrast(cases, o, totals) for o in [False, True])
        self.assertEqual(always["sr_delta_pp"], 0)
        self.assertEqual(always["delta_total_steps"], -22)
        self.assertEqual(legal["applied"], 1)
        self.assertEqual(legal["sr_delta_pp"], 5)
        self.assertEqual(legal["delta_total_steps"], -4)
        self.assertAlmostEqual(legal["corpus_mean_spl_delta"], .025)
