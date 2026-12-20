import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_boundary_probe as probe


class BoundaryProbeTest(unittest.TestCase):
    def setUp(self):
        self.p=np.array([[0.,0.,1.]])
        self.view=dict(pose=np.zeros(3),axes=np.eye(3),f=388.,
                       depth=np.ones((480,640)),mask=np.ones((480,640),bool))

    def test_location_grouping(self):
        poses={i:np.array([x,0.]) for i,x in enumerate([0.,.001,.25,.25,.35,.5])}
        self.assertEqual(probe.locations(poses,[np.array([0.,0.])]),[[2,3],[5]])

    def test_repeated_turns_are_not_new_positions(self):
        v=self.view
        self.assertFalse(probe.core(self.p,[[v,v,v]])[0])
        self.assertTrue(probe.core(self.p,[[v],[v]])[0])
        reject=dict(v,mask=~v['mask'])
        self.assertFalse(probe.core(self.p,[[v],[v,reject]])[0])

    def test_depth_disagreement_and_unknown_do_not_vote(self):
        for depth in (0.,.75,1.3,5.,float('nan')):
            v=dict(self.view,depth=np.full((480,640),depth))
            self.assertEqual(probe.evidence(self.p,v)[0],0)

    def test_same_station_is_rejected(self):
        v=self.view
        result,_=probe.score({'A':v,'B':v},[[v],[v]])
        self.assertEqual(result['selected'],'insufficient')
