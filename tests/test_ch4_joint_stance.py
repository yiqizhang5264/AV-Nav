"""Synthetic, simulator-free regression tests for approach planning."""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_joint_stance as dock


class TestJointApproach(unittest.TestCase):
    def setUp(self):
        self.grid = np.ones((601,601),bool)
        self.approved = np.array([[0.,0.],[.25,0.],[.5,0.]])
        self.p = np.zeros(2)
        self.hist = np.array([[.77,0.,.56]])
        self.shared = np.array([[.91,0.,.37]])

    def plan(self, remaining=20, yaw=0):
        return dock.move_plan(self.grid,self.approved,self.p,yaw,np.array([1.,0.]),
                              self.hist,self.shared,remaining,max_nodes=200)

    def test_unshared_near_edge(self):
        for _ in range(2):
            result=self.plan()
            self.assertEqual(result['steps'],1)
            np.testing.assert_allclose(result['next_xy'],[.25,0])
            self.assertTrue(all(dock.in_range(d) for d in result['distances']))
            self.hist,self.shared=self.shared,self.hist

    def test_turn_then_advance(self):
        self.assertEqual(self.plan(yaw=30)['steps'],2)

    def test_no_joint_interval(self):
        self.hist[0,0]=.5
        self.assertIsNone(self.plan())

    def test_unapproved_or_unsafe(self):
        self.approved=self.approved[[0]]
        self.assertIsNone(self.plan())
        self.approved=np.array([[.25,0.]])
        self.grid[dock.route.cell([.1,0])]=False
        self.assertIsNone(self.plan(remaining=2))

    def test_keep_stop_action_and_limits(self):
        self.assertIsNone(self.plan(remaining=1))
        self.assertIsNotNone(self.plan(remaining=2))
        self.assertTrue(dock.in_range(.35) and dock.in_range(.85))
        self.assertFalse(dock.in_range(.8501) or dock.in_range(.3499))

    def test_actual_landing(self):
        self.approved=np.array([[.25,.035]])
        self.assertIsNotNone(self.plan())
        self.approved=np.array([[.25,.037]])
        self.assertIsNone(self.plan(remaining=2))
