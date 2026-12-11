import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research/chapter4"))
from relay_attained_oracle import indicators, feasible_witnesses
from relay_review_evidence import metrics
from relay_actual_pose import planned_offset
import numpy as np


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

    def test_forced_qwen_does_not_count_as_native(self):
        v=dict(achieved=True,source_relative_identity="same_legal",force_review_accepted=True,
            native_accepted=False,commands=[],near_surface={"eroded_pixels":201,"legal_measurable_pixels":{"9":100}},
            accepted_zero_legal_overlap=False,accepted_ambiguous=False,accepted_other_or_new_legal=False,actual_review=1)
        self.assertEqual(metrics(v,9)["weak_forced_verified"],1)
        self.assertEqual(metrics(v,9)["verified_at_native_gate"],0)
        v["native_accepted"]=True
        self.assertEqual(metrics(v,9)["native_verified_reliable"],0)
        v["near_surface"]["legal_measurable_pixels"]["9"]=101
        self.assertEqual(metrics(v,9)["native_verified_reliable"],1)

    def test_relative_heading_and_short_translation_in_world_frame(self):
        np.testing.assert_allclose(planned_offset([0,0,0,1],0,[1,1]),[0,0,-.5],atol=1e-8)
        np.testing.assert_allclose(planned_offset([0,0,0,1],3,[1,2,3,1]),[.5,0,0],atol=1e-8)
