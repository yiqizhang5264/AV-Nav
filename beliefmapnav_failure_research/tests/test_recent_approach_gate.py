import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from recent_approach_gate import NearGate


def row(t, x, goal=0., action=1, mode="navigate"):
    return dict(t=t, robot_xy=[x, 0.], goal_xy=[goal, 0.], action=action, mode=mode)


def prime(arm="treatment", xs=(1.5, 1.25, 1.25, 1.)):
    gate = NearGate(arm)
    for t, x in enumerate(xs):
        gate.finish(row(t, x))
    return gate


class RecentApproachTests(unittest.TestCase):
    def decision(self, gate, t, position, goal=0., line=319, attempts=21):
        gate.observe_lookup(t, [goal, 0.], "navigate")
        return gate.check(t, [position, 0.], [goal, 0.], line, attempts)

    def test_control_never_changes_original_decision(self):
        gate = prime("control")
        first = self.decision(gate, 4, .8)
        self.assertTrue(first["qualifies"])
        self.assertFalse(first["release"])
        self.assertAlmostEqual(first["progress_m"], .7)
        self.assertEqual(gate.release_steps, [])
        gate.finish(row(4, .8, action=2, mode="explore"))
        self.assertIsNone(gate.reference)

    def test_three_actions_then_original_cap_and_only_one_window(self):
        gate = prime()
        for t, x in enumerate((.8, .65, .55, .5, .25), 4):
            event = self.decision(gate, t, x)
            self.assertEqual(event["release"], t < 7)
            gate.finish(row(t, x))
        self.assertEqual(gate.release_steps, [4, 5, 6])

    def test_lost_goal_changed_target_and_attempt_cap_cancel_grace(self):
        for next_goal, mode in ((None, "navigate"), ([.201, 0.], "navigate"), ([0., 0.], "explore")):
            gate = prime()
            self.assertTrue(self.decision(gate, 4, .8)["release"])
            gate.finish(row(4, .8))
            gate.observe_lookup(5, next_goal, mode)
            self.assertIsNone(gate.reference)
        gate = prime()
        self.assertTrue(self.decision(gate, 4, .8, line=300)["release"])
        gate.finish(row(4, .8))
        self.assertFalse(self.decision(gate, 5, .7, line=300, attempts=81)["release"])
        self.assertIsNone(gate.reference)

    def test_first_ineligible_turn_window_cannot_open_a_later_one(self):
        gate = NearGate("treatment")
        for t, a in enumerate((2, 2, 3, 3)):
            gate.finish(row(t, .95, action=a))
        first = self.decision(gate, 4, .95)
        self.assertEqual(first["progress_m"], 0.)
        self.assertFalse(first["release"])
        gate.finish(row(4, .95))
        self.assertFalse(self.decision(gate, 5, .65)["release"])
        self.assertIsNone(gate.first_qualifying)

    def test_reference_is_last_dispatched_aim_and_requires_current_consistency(self):
        gate = prime()
        self.assertFalse(self.decision(gate, 4, .8, goal=.201)["release"])
        gate = NearGate("treatment")
        for t in range(4):
            gate.finish(row(t, 1.5 - .1*t, goal=.21 if t == 0 else 0.))
        event = self.decision(gate, 4, .8)
        self.assertTrue(math.isclose(event["max_aim_drift_m"], .21))
        self.assertFalse(event["release"])


if __name__ == "__main__":
    unittest.main()
