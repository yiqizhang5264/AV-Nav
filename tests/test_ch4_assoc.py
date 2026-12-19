import unittest
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_assoc as assoc


class Assoc(unittest.TestCase):
    @staticmethod
    def make(x):
        mask=np.zeros((480,640),bool)
        left=240-round(x*200)
        mask[130:310,left:left+160]=True
        return dict(f=400,mask=mask,depth=np.full(mask.shape,2.),pose=np.array([x,0.,0.]),axes=np.eye(3))

    def test_plane(self):
        r,p=assoc.evaluate(dict(A=self.make(0),B=self.make(.30),C=self.make(-.30)))
        self.assertEqual(r['status'],'linked')
        self.assertTrue(np.all((p['A__B'][:,2:]-p['A__B'][:,:2])==[-60,0]))
        self.assertEqual(len(p['A__B']),160*180)

    def test_occluded_free_and_missing(self):
        a,b=self.make(0),self.make(.30)
        for val,status in ((1.,'insufficient'),(3.,'conflict'),(np.nan,'insufficient')):
            b['depth'][:]=val
            r,p=assoc.direction(a,b)
            self.assertEqual(r['status'],status)
            self.assertFalse(len(p))
        b=self.make(.3)
        b['mask'][:]=False
        self.assertEqual(assoc.evaluate(dict(A=a,B=b))[0]['status'],'conflict')

    def test_graph_veto_and_baseline(self):
        e={('B','C'):'pass',('A','B'):'pass',('A','C'):'insufficient'}
        self.assertEqual(assoc.decide('ABC',e),'linked')
        e['A','C']='conflict'
        self.assertEqual(assoc.decide('ABC',e),'conflict')
        self.assertEqual(assoc.decide('ABC',{('A','B'):'pass'}),'insufficient')
        self.assertEqual(assoc.evaluate(dict(A=self.make(0),B=self.make(.10)))[0]['status'],'insufficient')

    def test_uncertain_veto_never_adds_correspondences(self):
        a,b=self.make(0),self.make(.30)
        b['depth'][:,::3]=3.
        base,p=assoc.direction(a,b)
        guarded,q=assoc.direction(a,b,guard=(.01,.25))
        self.assertEqual(base['status'],'conflict')
        self.assertTrue(np.array_equal(p,q))
        self.assertEqual(guarded['ambiguous'],base['free'])
        b['depth'][:]=3.
        self.assertEqual(assoc.direction(a,b,guard=(.01,.25))[0]['status'],'conflict')
