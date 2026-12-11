import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec('numpy') and importlib.util.find_spec('scipy'), 'GP source geometry requires numpy/scipy')
class TestSourceBackground(unittest.TestCase):
    def test_nearest_outside_depth_and_camera_coordinate(self):
        import numpy as np
        from research.chapter4.gp_camera_occlusion import background,projected_zbuffer
        d=np.full((48,64),np.nan);d[24,32]=2.;d[24,33]=1.;m=np.zeros_like(d,dtype=bool);m[24,33]=True
        p=background(d,m);self.assertEqual(p.shape,(1,3));z=projected_zbuffer(p,[]);self.assertAlmostEqual(z[24,32],2.);self.assertTrue(np.isinf(z[24,33]))
        points=np.array([[0.,0.,-1.],[0.,0.,-2.],[0.,0.,1.]])
        self.assertAlmostEqual(projected_zbuffer(points,[])[24,32],1.)
        self.assertAlmostEqual(projected_zbuffer(points,[1])[24,32],.75)
        a=np.deg2rad(30);p=np.array([[2*np.sin(a),0.,-2*np.cos(a)]])
        self.assertAlmostEqual(projected_zbuffer(p,[3])[24,32],2.)
