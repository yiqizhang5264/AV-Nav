import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from ch4_dock_dispute import assess


class TestDockDispute(unittest.TestCase):
    def setUp(self):
        self.votes=[dict(votes={'0':'no'},n=1,usable=1)]
        self.boxes=[([320,235,350,245],.9)]
        cloud=np.array([[i/100,0,1.] for i in range(25)])
        self.frame=dict(f=100.,pose=np.zeros(3),axes=np.eye(3),depth=np.ones((480,640)),
                        historical=cloud,shared=cloud)
        self.poses=[[0.,0.,0.,0.]]

    def run_gate(self):
        return assess(self.votes,self.boxes,self.frame,[.25,0],self.poses)['reason']

    def test_only_requests_check(self):
        self.assertEqual(self.run_gate(),'request_check')
        self.poses.append([.25,0,90.,0.])
        self.assertEqual(self.run_gate(),'same_position')

    def test_ambiguous(self):
        self.boxes*=2
        self.assertEqual(self.run_gate(),'not_unique')

    def test_positive(self):
        self.votes[0]['votes']={'0':'yes'}
        self.assertEqual(self.run_gate(),'no_unique_usable_denial')

    def test_missing_depth(self):
        self.frame['depth'][:]=np.nan
        self.assertEqual(self.run_gate(),'insufficient_overlap')

    def test_repeated_pixel(self):
        self.frame['shared']=np.repeat([[0.,0.,1.]],100,axis=0)
        self.assertEqual(self.run_gate(),'insufficient_overlap')

    def test_box_unrelated(self):
        self.boxes=[([30,25,130,180],.98)]
        self.assertEqual(self.run_gate(),'insufficient_overlap')
