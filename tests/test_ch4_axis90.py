import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from ch4_axis90 import Heading,select_window,change
from ch4_sector_review import Station,Plan


class Axis90(unittest.TestCase):
    def window(self,arcs,angles,**kw):
        return select_window(dict(front_yaw_deg=170.),arcs,np.array(angles),
                             np.zeros((len(angles),2)),[0.,0.],**kw)

    def test_balanced_preserves_midline_and_holes(self):
        a,b,d=self.window([(-70,-15),(-10,10),(25,80)],[-40,0,28])
        self.assertEqual(b,(-45,0,45))
        self.assertEqual(a,[(-45,-15),(-10,10),(25,45)])
        self.assertEqual(d['selected'],170)

    def test_opposite_sign(self):
        a,b,d=self.window([(117,243)],[120,180,240])
        self.assertEqual(b,(135,180,225))
        self.assertEqual(d['selected'],-10)

    def test_shift(self):
        a,b,d=self.window([(-30,90)],[0,30,60])
        self.assertEqual(b,(-30,15,60))
        self.assertEqual(d['center'],-175)

    def test_narrow_cumulative(self):
        a,b,d=self.window([(-60,-40),(5,45)],[-55,10,15])
        self.assertEqual(b,(-60,15,45))

    def test_semantic_shift_and_frozen_repair(self):
        a,b,d=self.window([(-70,80)],[-20,20,50],semantic=-169)
        self.assertEqual(b,(-24,21,66))
        self.assertEqual(d['center'],-169)
        self.assertFalse(self.window([(-70,80)],[-60],semantic=170,frozen=-169)[0])

    def test_reject_prefix_and_correlated_weak_observations(self):
        h=Heading(123)
        self.assertFalse(h.add(123,[0,0],-50,1))
        self.assertIsNone(h.yaw)
        self.assertTrue(h.add(124,[0,0],179,1))
        self.assertFalse(h.add(125,[.1,0],60,.8))
        self.assertTrue(h.add(126,[.5,0],-179,1))
        self.assertAlmostEqual(abs(h.yaw),180)
        self.assertFalse(h.add(127,[1,0],10,1))
        self.assertAlmostEqual(abs(h.yaw),180)

    def test_stable_plans_ignore_station_permutation(self):
        def make(pos):
            q=tuple(Station((x,0.),0.,2.,.1,True) for x in pos)
            return Plan('s','i','couch',1,1,(-45,0,45),q,tuple('ABC'),tuple('ABC'))
        shots={s:dict(yaw=0,pitch=0)for s in 'ABC'}
        p=make([1,2,3])
        self.assertFalse(change(p,make([2,1,3.1]),shots,shots))
        self.assertTrue(change(p,make([1,2,3.25]),shots,shots))
        self.assertTrue(change(p,p,shots,dict(shots,A=dict(yaw=30,pitch=0))))

    def test_en_route_crop_cannot_preempt_first_valid_station(self):
        from ch4_axis90_live import Controller
        from unittest.mock import Mock
        c=Controller.__new__(Controller)
        c.reached=set()
        c.headings={'obj':Heading(12)}
        c.phase,c.track,c.t='trip','obj',13
        c.xy,c.yaw,c.pitch=(1.,0.),-90.,0.
        c.log=Mock()
        c.consider=Mock(return_value=False)
        self.assertFalse(c.request_round(dict(updated=True,index=1),.4))
        c.consider.assert_not_called()
        c.t=15
        self.assertFalse(c.reconsider_at_station())
        c.consider.assert_called_once_with(None)
        c.t=16
        c.request_round(dict(updated=True,index=0),0)
        c.consider.assert_called_with(None)
        c.xy=(1.25,0.)
        c.request_round(dict(updated=True,index=0),0)
        c.consider.assert_called_with(0)
