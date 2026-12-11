import importlib.util
import sys
import unittest
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec('cv2'), 'archived renderer uses server OpenCV')
class TestFrontierArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source_dir = str(Path(__file__).resolve().parents[1] / 'research' / 'chapter4')
        sys.path.insert(0,source_dir)
        try:
            import frontier_blind_audit, frontier_pose_pair, frontier_title_review, natural_cue_opportunity
        finally:
            sys.path.remove(source_dir)
        cls.audit=frontier_blind_audit
        cls.pose=frontier_pose_pair
        cls.review=frontier_title_review
        cls.cue=natural_cue_opportunity

    def test_jpeg_cardinal_arrow_and_independent_yellow_ring(self):
        import cv2
        import numpy as np
        p=np.full((160,160,3),255,np.uint8)
        cv2.circle(p,(85,72),8,(255,0,0),-1)
        cv2.line(p,(85,72),(75,72),(0,0,0),3)
        p=cv2.imdecode(cv2.imencode('.jpg',p)[1],cv2.IMREAD_COLOR)
        d=self.pose.decode(p,self.pose.nearby(85,72,1),'frontier')
        self.assertTrue(d['verified']);self.assertEqual(d['degrees'],90)
        a=np.full((160,160,3),255,np.uint8); cv2.circle(a,(35,72),5,(0,255,255),3)
        b=a.copy();cv2.circle(a,(85,20),5,(0,255,255),3)
        ring=self.audit.yellow_ring([a,b]);self.assertTrue(ring['verified']);self.assertEqual(ring['center'],[35,72])

    def test_moving_and_frozen_arrivals_are_distinct(self):
        ep=dict(uid='x',success=1,scene='a',steps=[dict(policy_step=0,mode='explore',planned=0,body={'uv':[30,10],'yaw':0},ring={'center':[10,10],'verified':True}),dict(policy_step=1,mode='explore',planned=180,body={'uv':[20,10],'yaw':0},ring={'center':[5,10],'verified':True})])
        self.assertEqual(self.audit.adjudicate(ep)['fate'],'arrival_fully_tracked')
        self.assertEqual(self.review.moving(ep,{},.50)['state'],'end_or_horizon')

    def test_logged_marker_window_respects_origin_and_index(self):
        def r(t,sig=()):return dict(policy_step=t,action=1,mode='explore',derived_signals=sig,action_line=t+1)
        signal=['detected_candidate_print']
        self.assertEqual(self.cue.window([r(11,signal),r(12)])['state'],'marker_precedes_eligible_origin')
        outcome=self.cue.window([r(12),r(13),r(14,signal)])
        self.assertIsNone(outcome['windows'][1]['marker_step']);self.assertEqual(outcome['windows'][2]['marker_step'],14)
        self.assertEqual(self.cue.window([r(12),r(14)])['state'],'nonconsecutive_actions')
