import unittest,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import ch4_trip_geometry as g
class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.d=dict(center=np.array([0.,0.]),size=[2.,.9,.85],front=np.array([1.,0.]),
                tangent=np.array([0.,1.]),front_yaw_deg=0.,focal=388.19,height=.88)
    def test_ideal(self):
        w=g.ideal(self.d)
        for k,theta in zip("ABC",[-45,0,45]):
            self.assertAlmostEqual(theta,g.polar(self.d,w[k]['xy'])[1])
            self.assertGreaterEqual(w[k]['edge'],.05)
    def test_no_crop(self):
        self.assertFalse(g.aims(self.d,np.array([.9,0.])))
        self.assertTrue(g.aims(self.d,np.array([2.4,0.])))
    def test_side(self):
        p=np.array([2.,0.])
        self.assertFalse(g.band_clear(self.d,p,dict(yaw=180,pitch=0),np.array([[1.35,.51,.85]])))
        self.assertTrue(g.band_clear(self.d,p,dict(yaw=180,pitch=0),np.array([[1.35,.01,.85]])))
    def test_endpoint_is_feasible(self):
        free=np.ones((601,601),bool)
        wp,_,_=g.route.lattice(free,np.zeros(2),0,np.array([.125,0]),0,
                              tolerance=.15,terminal=lambda p:p[0]>.20)
        self.assertAlmostEqual(wp[-1][0],.25)
