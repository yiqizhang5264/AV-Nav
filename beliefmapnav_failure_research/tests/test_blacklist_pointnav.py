from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from replay_blacklist_pointnav import window


def row(t, x, mode="explore"):
    return dict(t=t,mode=mode,events=[] if x is None else [
        dict(kind="pointnav",goal=[x,0],allow_stop=False),
        dict(kind="pointnav_network",action=2)])


class ResetWindowTests(unittest.TestCase):
    def test_uses_latest_reset_and_predivergence_goal(self):
        rows=[row(0,None),row(1,1),row(2,2),row(3,2.01),row(4,2.05)]
        calls=window(rows,4,[1.5,0])
        self.assertEqual([c["t"] for c in calls],[2,3,4])
        self.assertEqual(calls[-1]["prior"],[2.01,0])

    def test_rejects_unknown_hidden_update_between_calls(self):
        with self.assertRaisesRegex(ValueError,"recurrent update"):
            window([row(0,1),row(1,None),row(2,1)],2,[2,0])
        with self.assertRaisesRegex(ValueError,"recurrent update"):
            window([row(0,1),row(1,1,"climb_stair")],1,[2,0])

    def test_requires_definite_factual_and_treatment_reset(self):
        with self.assertRaisesRegex(ValueError,"reset-anchored"):
            window([row(0,.1),row(1,.101)],1,[2,0])
        with self.assertRaisesRegex(ValueError,"fresh recurrent"):
            window([row(0,1),row(1,1)],1,[1.1,0])
        self.assertEqual(len(window([row(0,.1),row(1,1)],1,[2,0])),1)

    def test_does_not_silently_treat_stop_heuristic_as_network_output(self):
        r=row(0,1)
        r["events"].pop()
        with self.assertRaisesRegex(ValueError,"recurrent update"):
            window([r],0,[2,0])


if __name__ == "__main__":
    unittest.main()
