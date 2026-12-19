import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from ch4_oa_fusion import estimate, orient, weight
from oa_score import wrap


class Geometry(unittest.TestCase):
    def setUp(self):
        self.g = dict(front_yaw_deg=-90., front=np.array([0.,-1.]),
                      tangent=np.array([1.,0.]), center=np.zeros(2), size=[2.,1.,1.])
        self.p = np.array([[x,y,0.] for x in np.arange(-1,1.01,.1)
                           for y in np.arange(-.5,.51,.1)])

    def test_rigid(self):
        new = orient(self.g, 180.)
        np.testing.assert_allclose(new['front'], [-1.,0.], atol=1.e-7)
        np.testing.assert_allclose(new['tangent'], [0.,-1.], atol=1.e-7)
        self.assertEqual(new['size'], self.g['size'])
        self.assertEqual(self.g['front_yaw_deg'], -90.)
        np.testing.assert_array_equal(new['center'], self.g['center'])

    def test_circular_and_baseline(self):
        rows = [dict(quality=.5,yaw=a,t=i,xy=[x,0.]) for i,(x,a) in
                enumerate([(0.,179.),(.25,-179.),(.28,-179.)])]
        out = estimate(self.g,self.p[:,[1,0,2]],rows)
        self.assertLessEqual(abs(wrap(out['yaw']-180.)),1.)
        self.assertEqual(out['support'], [2,0])

    def test_axial_sign(self):
        for a in (-90.,90.):
            obs = [dict(quality=.03,yaw=a,t=0,xy=[0.,0.])]
            self.assertEqual(estimate(self.g,self.p,obs)['yaw'],a)

    def test_undefined(self):
        self.assertEqual(weight([20,20,70,100],.9,.35),0.)
        self.assertEqual(estimate(self.g,self.p,[])['yaw'],-90.)
