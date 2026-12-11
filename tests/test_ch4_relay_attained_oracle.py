import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research/chapter4"))
from relay_attained_oracle import indicators, feasible_witnesses


class TestObservedBranchOpportunity(unittest.TestCase):
    def test_matching_source_reach_range_and_score_have_distinct_roles(self):
        b=dict(achieved=True,commands=[],motions=[],
               near_surface=dict(eroded_pixels=400,measurable_pixels=250,legal_measurable_pixels={"7":150,"8":100}),
               detections=[dict(confidence=.80,gt=[dict(instance=7,mask_iou=.50),dict(instance=8,mask_iou=.25)])])
        self.assertEqual(indicators(b,7),dict(matched=True,strong=True,direct=False,strong_direct=False))
        self.assertFalse(any(indicators(b,8).values()))
        b["near_surface"]["legal_measurable_pixels"]["7"]=200
        self.assertTrue(indicators(b,7)["strong_direct"])
        b["achieved"]=False
        self.assertFalse(any(indicators(b,7).values()))

    def test_restrict_budget_and_retain_cheapest_witness(self):
        pool={"stay":{"cost":0,"indicators":{"direct":False}},
              "first":{"cost":2,"indicators":{"direct":True}},
              "later":{"cost":4,"indicators":{"direct":True}}}
        self.assertEqual(feasible_witnesses(pool,1,"direct"),[])
        self.assertEqual(feasible_witnesses(pool,2,"direct"),[(2,"first")])
        self.assertEqual(feasible_witnesses(pool,None,"direct"),[(2,"first"),(4,"later")])
