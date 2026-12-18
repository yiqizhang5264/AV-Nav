import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_sector_live as live


class LivePoseTest(unittest.TestCase):
    def test_identity_survives_center_drift_and_preserves_budget(self):
        old=live.ReviewBudget('obj',{(2,1),(7,0)},np.array([1.,2.]),np.zeros(2),60,3)
        probe=dict(associated_boxes=[[7,0]],center=[1.7,2.])
        record,reason=live.continue_track({'obj':old},probe,[1.,1.],100)
        self.assertIs(record,old)
        self.assertEqual(reason,'round_limit')
        probe['associated_boxes']=[[7,1]]
        self.assertEqual(live.continue_track({'obj':old},probe,[1.,1.],100),(None,None))

    def test_reactivation_after_partial_attempt(self):
        old=live.ReviewBudget('a',{(9,1)},np.zeros(2),np.zeros(2),10,2)
        candidate=dict(associated_boxes=[[9,1]],center=[1.,2.])
        self.assertEqual(live.continue_track({'a':old},candidate,[1.,1.],12)[1],'no_new_baseline')
        track,error=live.continue_track({'a':old},candidate,[1.,1.],60)
        self.assertIsNone(error)
        self.assertEqual(track.rounds+1,3)
        other=live.ReviewBudget('b',{(7,1)},np.ones(2),np.zeros(2),20,1)
        candidate['associated_boxes'].append([7,1])
        self.assertEqual(live.continue_track({'a':old,'b':other},candidate,[1.,1.],60)[1],'ambiguous_history')

    def test_live_support(self):
        x=np.array([0.,0.,.88])
        axes=np.array([[0,0,1],[-1,0,0],[0,-1,0]],float)
        depth=np.full((480,640),2.)
        P=np.array([[2.,.05,.65],[2.,-.03,.78]])
        frame=x,axes,depth
        self.assertTrue(live.check_shot(frame,P,388.)['valid'])
        depth[:,620:]=.6
        self.assertFalse(live.check_shot(frame,P,388.)['valid'])
        depth[:]=1.7
        self.assertFalse(live.check_shot(frame,P,388.)['valid'])

    def test_yaw_cross(self):
        self.assertEqual(live.yaw_action(165,-135),2)
        self.assertIsNone(live.yaw_action(-180,179))
        self.assertEqual(live.yaw_action(0,-60),3)
