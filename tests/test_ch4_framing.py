import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_framing as framing
import ch4_view_route as route


class Geometry(unittest.TestCase):
    def test_agreement_refits_and_inconsistent_views_defer(self):
        xy=np.mgrid[-1:1:21j,-.4:.4:18j].reshape(2,-1).T
        pts=np.column_stack((xy,[.4]*len(xy)))
        g=dict(center=[.35,.2],bottom_z_m=0,size=[1.,1.,1.],
               prior=dict(intervals=[[1.,1.8,2.2],[.6,.8,1.],[.3,.6,1.]]))
        obs=[([0,-2],-85,1.),([1,-2],-95,1.)]
        est,why=framing.estimate(g,[pts],obs,-90.)
        np.testing.assert_allclose(est['center'],[0.,0.],atol=.01)
        self.assertAlmostEqual(est['front_yaw_deg'],-90.)
        self.assertIsNone(framing.estimate(g,[pts],obs[:1],-85.)[0])
        obs[1]=([1,-2],45,1.)
        self.assertIsNone(framing.estimate(g,[pts],obs,-90.)[0])

    def test_clipping_uses_overlapping_box(self):
        p=dict(bbox=[120,100,590,330])
        self.assertFalse(framing.clipped([dict(box=[0,10,55,55])],p))
        self.assertTrue(framing.clipped([dict(box=[100,100,640,320])],p))

    def test_lattice_prefers_reliable_terminal_over_early_arrival(self):
        grid=np.ones((route.N,route.N),bool)
        args=(grid,[0,0],0,[.46,0],0)
        a=route.lattice(*args,tolerance=.24999)
        b=route.lattice(*args,tolerance=.24999,view_cost=lambda xy:2*(np.linalg.norm(xy-[.46,0])/.25)**2)
        self.assertAlmostEqual(a[0][-1][0],.25)
        self.assertAlmostEqual(b[0][-1][0],.50)

    def test_intermediate_risk_preserves_legality(self):
        grid=np.ones((route.N,route.N),bool)
        risk=np.zeros_like(grid,dtype=float)
        risk[route.cell([.25,0])]=3
        pts,cost,_=route.lattice(grid,[0.,0.],0,[.50,0],0,travel_risk=risk)
        self.assertAlmostEqual(cost,5.)
        np.testing.assert_allclose(pts[-1],[.5,0.])
