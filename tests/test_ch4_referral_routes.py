import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research"/"chapter4"))
from two_route_audit import choose, projected_boxes


class RouteTests(unittest.TestCase):
    def test_bearing_compatibility_never_becomes_identity(self):
        strong=[dict(confidence=.81,xyxy=[1,1,3,3])]
        self.assertEqual(choose("two_route",False,strong,False,[[0,0,2,2]]),("independent_track",0))
        self.assertEqual(choose("strict",False,strong,False,[[0,0,2,2]]),("unresolved",None))
        self.assertEqual(choose("two_route",False,strong,True,[]),("bound_source",0))

    def test_ambiguous_tracks_defer_and_high_scores_alone_can_disagree(self):
        strong=[dict(confidence=.84,xyxy=[1,1,3,3]),dict(confidence=.85,xyxy=[2,2,4,4])]
        self.assertEqual(choose("two_route",False,strong,False,[[1,1,4,4]]),("multiple_origin_hypotheses",None))
        self.assertEqual(choose("any_high",False,strong,False,[]),("independent_track",1))
        self.assertEqual(choose("two_route",False,strong,False,[[8,8,9,9]]),("no_origin_support",None))

    def test_invalid_depth_keeps_bearing_geometry(self):
        b=[12,20,90,60]
        boxes=projected_boxes(b,(120,160),[],0,[])
        for box in boxes:
            self.assertTrue(all(abs(a-c)<1.e-8 for a,c in zip(box,b)))
