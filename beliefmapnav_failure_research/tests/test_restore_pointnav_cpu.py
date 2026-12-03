"""Check the scope and clock used to compare local checkpoint captures."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from restore_pointnav_cpu import WEIGHT, historical_inputs


class HistoricalPointNavInputsTests(unittest.TestCase):
    def make(self, directory):
        prefix=directory/"prefix.jsonl"
        depth=directory/"depth.json"
        begin={"pointnav/hidden":"begin","pointnav/previous_action":"p","policy/_last_goal":"g"}
        at_gate=dict(begin)
        at_gate["pointnav/hidden"]="gate"
        rows=[dict(phase="header",uid="A:1"),dict(phase="begin",t=2,groups=begin),
              dict(phase="branch",t=2,groups=at_gate),dict(phase="footer")]
        prefix.write_text("".join(json.dumps(r)+"\n" for r in rows))
        depth.write_text(json.dumps(dict(uid="A:1",weight_sha256=WEIGHT,
              frame_checks=[dict(t=2,xy=[0,1],heading=0.5,normalized_depth_sha256="d")])))
        capture=dict(t=2,input_sha256={"hidden":"gate","previous_action":"p","last_goal":"g"},
                     robot_xy=[0,1],robot_heading=.5,normalized_depth_bytes_sha256="other")
        return prefix,depth,capture

    def test_branch_preferred_and_missing_times_remain_unknown(self):
        with tempfile.TemporaryDirectory() as t:
            p,d,c=self.make(Path(t))
            a,b=historical_inputs(p,d,"A:1",[c,dict(c,t=3)])["rows"]
        self.assertEqual(a["phase"],"branch")
        self.assertTrue(a["comparisons"]["hidden"])
        self.assertFalse(a["comparisons"]["normalized_depth_vs_previous_rerender"])
        self.assertTrue(a["comparisons"]["heading_vs_previous_rerender"])
        self.assertIsNone(b["phase"])
        self.assertTrue(all(x is None for x in b["comparisons"].values()))

    def test_foreign_uid_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            p,d,c=self.make(Path(t))
            with self.assertRaisesRegex(ValueError,"UID"):
                historical_inputs(p,d,"B:2",[c])


if __name__=="__main__":
    unittest.main()
