import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_adaptive_geometry as ag

class AdaptiveTests(unittest.TestCase):
    def test_contour_boundary(self):
        p=np.zeros((12,12),bool)
        p[4:10,4:10]=1
        p[0,:3]=1
        s=np.array([[6,6],[8,8]])
        self.assertTrue(ag.component_check(p,s)['ok'])
        p[0:5,5]=1
        self.assertFalse(ag.component_check(p,s)['ok'])
    def test_cycle_guard(self):
        import ch4_view_route as route
        free=np.ones((601,601),bool)
        p=np.zeros(2)
        self.assertEqual(route.tracked_action(-150,[-1.,0],free,p),3)
        self.assertEqual(route.tracked_action(180,[-1.,0],free,p),1)
        free[route.cell([-.15,0])]=False
        self.assertIsNone(route.tracked_action(180,[-1.,0],free,p))
    def setUp(self):
        self.g=dict(anchor=.5,front=np.array([0.,1.]),tangent=np.array([1.,0.]),
            size=[2.,1.,1.],prior={'intervals':[[1.5,2.,2.5]]},near=.5,seat=.5,observed_span=.6)
    def test_mask(self):
        q=np.zeros((12,12,3));q[:,:,2]=.5
        z=np.ones((12,12))
        roi=np.zeros_like(z,dtype=bool);roi[:4,:]=True
        h,_,valid=ag.strip_sample(self.g,q,z,roi)
        self.assertEqual(h.sum(),3)
        self.assertEqual(valid.sum(),3)
    def test_separated_surface(self):
        h=np.zeros(201,int)
        h[100:110]=20;h[111:115]=20
        g,r=ag.estimate(self.g,h)
        self.assertEqual(r["span"],[0.,1.])
        np.testing.assert_allclose(g["center"],[.5,0])
    def test_no_seed(self):
        g,r=ag.estimate(self.g,np.zeros(201,int))
        self.assertIs(g,self.g)
        self.assertFalse(r['update'])
    def test_behind(self):
        p=ag.projected_mask_seed(np.array([[0.,0.,-1.],[.05,0.,-2.],[0.,0.,1.]]),np.zeros(3),np.eye(3),np.ones((480,640)),388.)
        self.assertEqual(p.tolist(),[[320,240]])
