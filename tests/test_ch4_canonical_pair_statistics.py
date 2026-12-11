import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research"/"chapter4"))
from canonical_pair_report import paired_aggregate


class CanonicalPairedStatisticsTests(unittest.TestCase):
    def test_recovery_and_regression_share_one_denominator(self):
        def result(s):
            return dict(success=s,spl=.5*s,steps=10,observed_path_m=1.,qwen_requests=2,worker_s=3.)
        pairs=[(str(i),"scene"+str(i%2),"bed",result(a),result(b)) for i,(a,b) in enumerate([(0,1),(1,0),(0,1),(1,1)])]
        s=paired_aggregate(pairs)
        self.assertEqual(s["n"],4);self.assertEqual(s["failure_to_success"],2)
        self.assertEqual(s["success_to_failure"],1);self.assertEqual(s["net_recovered"],1)
        self.assertEqual(s["sr_net_percentage_points"],25)
        self.assertAlmostEqual(s["delta"]["spl"]["mean"],.125)
        self.assertEqual(s["delta"]["steps"]["scene_ci95"],[0.,0.])
