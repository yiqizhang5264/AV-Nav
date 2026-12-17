import unittest,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_stand_guard as guard
import ch4_trip_geometry as tg
import ch4_view_route as route

class StandTests(unittest.TestCase):
    def test_fixed_rays(self):
        g=dict(center=np.array([.5,.2]),front_yaw_deg=-93.)
        for az in [-45,0,45]:
            aim=g['center']+tg.unit(az-93)*2
            self.assertLess(guard.ray_error(g,aim,az)['cross_m'],1e-8)
            self.assertAlmostEqual(guard.ray_error(g,2*g['center']-aim,az)['cross_m'],2)
            grid=np.ones((601,601),bool)
            candidates,s=guard.ray_candidates(g,dict(r=2,angle=az),grid,[],[],lambda x:{'yaw':90})
            self.assertAlmostEqual(candidates[0]['dev'],0.)
            self.assertLess(np.linalg.norm(candidates[0]['xy']-aim),1e-6)
            self.assertFalse(guard.ray_candidates(g,dict(r=2,angle=az),~grid,[],[],lambda x:True)[0])

    def test_frame_and_open_ranges(self):
        g=dict(center=np.zeros(2),front_yaw_deg=0.,front=np.array([1.,0.]),
               tangent=np.array([0.,1.]),size=[2.,.8,.8],height=.88,focal=388.)
        goal=dict(angle=0,r=2.)
        grid=np.zeros((601,601),bool)
        grid[route.cell([1.,0.])]=True
        a=guard.explain_ray(g,goal,grid,[],[])
        self.assertTrue(a['open_cm'] and a['frame_cm'])
        self.assertFalse(a['intersection_cm'])
        grid[:]=True
        b=guard.explain_ray(g,goal,grid,[],[])
        pool,stat=guard.ray_candidates(g,goal,grid,[],[],lambda xy:next(iter(tg.aims(g,xy)),None))
        self.assertEqual(len(b['intersection_cm']),len(pool))
        self.assertEqual(len(b['open_cm']),stat['open_cells'])

    def test_free_rays(self):
        rot=np.array([[[0.,0.,-1.],[-1.,0.,0.],[0.,1.,0.]]])
        for distance,expected in [(3.,[1]*4),(.1,[0]*4),(2.,[0]*4),(5.,[0]*4)]:
            depth=np.full((1,96,160),distance)
            result=guard.confirm_profile([2.,0.],0.,.88,np.array([[0.,0.,.88]]),rot,depth,388.,.5,5.)
            self.assertEqual(result,expected)

    def test_raw_hit_or_tsdf_hit_or_unknown(self):
        s=guard.StandGuard.__new__(guard.StandGuard)
        for n,m,known,allow in [(0,0,True,True),(0,1,True,False),(3,0,True,False),(0,0,False,False)]:
            s.check=lambda *x: dict(raw=dict(n=n),tsdf=dict(n=m))
            s.evidence=lambda *x:dict(known=known)
            self.assertEqual(s.assess([0,0],[1,0],0.)['allow'],allow)
