import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research/chapter4"))
from ray_relay import nominal,source_plans,ray_scores,select,fit_price


class TestCensoredRayRelay(unittest.TestCase):
    def test_center_bearing_distinct_from_range_certainty(self):
        depth=np.ones((480,640),dtype=np.float32);mask=np.zeros_like(depth,dtype=bool)
        mask[180:300,260:380]=True
        q=ray_scores(depth,mask)
        self.assertEqual(q["scores"]["censored"]["stay"],0)
        self.assertEqual(q["scores"]["point"]["forward"],1)
        self.assertGreater(q["scores"]["censored"]["straight4"],q["scores"]["censored"]["forward"])
        self.assertEqual(select(q,.01,"point"),"forward")
        self.assertEqual(select(q,.01,"censored"),"straight4")

    def test_no_box_no_motion_and_budget(self):
        d=np.ones((480,640),dtype=np.float32)
        q=ray_scores(d,np.zeros_like(d,dtype=bool))
        self.assertEqual(select(q,0),"stay")
        a,_=fit_price([q]);self.assertEqual(a,0)

    def test_known_obstacle_suppresses_straight_control(self):
        d=np.ones((480,640),dtype=np.float32);d[270:440,280:360]=.05
        mask=np.zeros_like(d,dtype=bool);mask[50:100,200:230]=True
        q=ray_scores(d,mask)
        self.assertFalse(q["clear"]["straight4"])
        self.assertTrue(q["clear"]["stay"])
