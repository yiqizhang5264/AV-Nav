import unittest
import numpy as np
from scripts import ch4_view_route as r


class RouteTests(unittest.TestCase):
    def test_alignment_is_not_same_centre_or_a_full_step(self):
        self.assertTrue(r.can_align([0.,0.],[.15,0.],[],True))
        self.assertFalse(r.can_align([0.,0.],[.2499998,0.],[],True))
        self.assertFalse(r.can_align([0.,0.],[.08,0.],[[.05,0.]],True))
        self.assertFalse(r.can_align([0.,0.],[.07,0.],[],False))

    def test_bearing_at_realized_position(self):
        o=[0.,0.]
        self.assertEqual(r.transport_yaw([1.,0.],o,o,30)['discrete'],30)
        self.assertEqual(r.transport_yaw([1.,0.],o,[0.,1.],30)['discrete'],0)
        self.assertIsNone(r.transport_yaw([1.,0.],o,[1.,0.],30))

    def setUp(self):
        self.grid = np.zeros((r.N,r.N),bool)
        self.grid[295:306,295:306] = True

    def test_wall(self):
        self.grid[300,295:304] = False
        a,b=(296,300),(304,300)
        path=r.search(self.grid,a,b)
        self.assertFalse(r.clear(self.grid,r.metric(a),r.metric(b)))
        self.assertTrue(any(y>=304 for x,y in path))
        self.assertTrue(len(r.simplify(self.grid,r.metric(a),path,r.metric(b)))>1)
        self.grid[300,:]=False
        self.assertFalse(r.search(self.grid,a,b))

    def test_corner(self):
        self.grid[:]=False
        self.grid[300,300]=self.grid[301,301]=True
        self.assertFalse(r.search(self.grid,(300,300),(301,301)))

    def test_deviation_and_cap(self):
        self.assertEqual(r.ATTEMPTS,2)
        self.assertAlmostEqual(r.deviation([0,1.1],[0,1],np.zeros(2)),.1)
        self.assertAlmostEqual(r.deviation([-1,0],[0,1],np.zeros(2)),np.pi/2)

    def test_policy_stop(self):
        args=(0,0,np.array([.25,0]),self.grid,np.zeros(2))
        self.assertEqual(r.endpoint_action(*args,False),0)
        self.assertEqual(r.endpoint_action(*args,True),1)
        self.grid[302,300]=False
        self.assertIsNone(r.endpoint_action(*args,True))

    def test_lattice_reachable_and_unreachable(self):
        g=np.zeros_like(self.grid)
        g[270:331,270:331]=True
        p,cost,_=r.lattice(g,[0.,0.],0,[.5,.25],90)
        self.assertAlmostEqual(np.linalg.norm(p[-1]-[.5,.25]),0)
        self.assertEqual(cost,6)
        g[:]=False
        g[300,300]=True
        self.assertEqual(r.lattice(g,[0.,0.],0,[.5,0.],0)[0],[])

    def test_forward_drift_away_from_approach(self):
        args=(1,30,np.array([1.,0.]),np.ones_like(self.grid),np.zeros(2),True)
        self.assertEqual(r.endpoint_action(*args),1)
        self.assertEqual(r.endpoint_action(*args,corridor=True),3)
