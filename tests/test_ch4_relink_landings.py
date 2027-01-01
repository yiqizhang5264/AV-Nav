import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_relink_stand as stand
from ch4_joint_stance import move_plan


class TestLanding(unittest.TestCase):
    def setUp(self):
        self.grid=np.ones((stand.route.N,stand.route.N),bool)
        self.p=np.zeros(2)
        self.pos=np.array([.25,0.])
        self.alt=.25*stand.unit(30)

    def test_waypoint_cannot_bypass_endpoint_safety(self):
        approved=np.array([self.p,2*self.pos])
        pts=np.array([[1.19,0,.4]])
        plan=lambda grid: move_plan(grid,approved,self.p,0,np.array([1.2,0]),pts,pts,9)
        self.assertIsNotNone(plan(self.grid))
        mask,_=stand.landing_grid(self.grid,approved,self.p,0,[])
        self.assertIsNone(plan(mask & self.grid))
        self.assertTrue(self.grid.all())

    def test_reject_failed_direction_keep_lateral(self):
        pts=np.array([self.pos,self.alt])
        mask,_=stand.landing_grid(self.grid,pts,self.p,0,[(self.p,0)])
        self.assertFalse(mask[stand.route.cell(self.pos)])
        self.assertTrue(mask[stand.route.cell(self.alt)])
        self.assertTrue(mask[stand.route.cell(self.p)])

    def test_tolerance_and_unknowns(self):
        for d in [.034,.038]:
            pts=np.array([self.pos+np.array([0.,d])])
            m,_=stand.landing_grid(self.grid,pts,self.p,0,[])
            self.assertEqual(m[stand.route.cell(self.pos)],d<.036)
        m,_=stand.landing_grid(self.grid,np.empty((0,2)),self.p,0,[])
        self.assertFalse(m[stand.route.cell(self.alt)])
