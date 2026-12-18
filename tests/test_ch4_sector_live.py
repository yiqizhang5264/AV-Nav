import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_sector_live as live


class LivePoseTest(unittest.TestCase):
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
