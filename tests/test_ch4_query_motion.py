import sys
import unittest
from pathlib import Path

import numpy as np


sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research/chapter4"))
from query_motion_policy import ARMS, REFERENCE, choose, features, fit
from score_source_review import assess


class QueryMotionTests(unittest.TestCase):
    def test_saturated_depth_is_distinct_from_missing_and_measured(self):
        z=np.zeros((480,640),dtype="f4")
        mask=np.zeros_like(z,bool)
        mask[0,:4]=True
        z[0,:4]=[0,.5,1,np.nan]
        self.assertEqual(features(.6,mask,z),[.6,4/(480*640),.25,.25])

    def test_abstains_with_no_supported_gain_and_preserves_native_strong(self):
        scores={a:dict(any_legal=0,zero=0,cost=0,calls=0) for a in ARMS}
        r=dict(scene="a",features=[.55,.1,.7,.1],results=scores)
        m=fit([r,dict(r,scene="b")],"rgbd")
        self.assertEqual(choose(m,"rgbd",r["features"]),REFERENCE)
        better=np.zeros_like(m)
        better[:,0,ARMS.index("review_stay")]=.3
        self.assertEqual(choose(better,"rgbd",r["features"]),"review_stay")
        self.assertEqual(choose(better,"rgbd",[.81,.1,0,1]),REFERENCE)

    def test_query_then_move_reports_both_calls_and_new_instance(self):
        def branch(conf,ids,motion):
            return dict(detections=[dict(confidence=conf,gt=[dict(instance=i,mask_iou=j) for i,j in ids])],
                        commands=motion,achieved=True)
        row=dict(acquired=True,branches=dict(stay=branch(.65,[(1,.8)],[]),forward=branch(.9,[(2,.7)],[1])))
        calls=dict(stay=dict(status="reviewed",score=.65,parse_ok=True,parsed="no"),
                   forward=dict(status="reviewed",score=.9,parse_ok=True,parsed="yes"))
        z=assess(row,calls,"review_first_then_native_forward")
        self.assertEqual((z["calls"],z["cost"],z["correct"],z["any_legal"]),(2,1,0,1))
