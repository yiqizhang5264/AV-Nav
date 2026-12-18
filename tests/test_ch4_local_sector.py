import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_local_sector as local
import ch4_view_route as route


def geometry():
    return dict(center=[2.,0.],height=.88,size=[.75,.50,.70],bottom_z_m=0.,
                front_yaw_deg=180.,front=[-1.,0.],tangent=[0.,-1.],
                focal=320/math.tan(math.radians(39.5)),
                surface=np.array([[1.75,a,z] for a in [-.25,0.,.25] for z in [.2,.5]]))


def room(g):
    """Analytic depth rays to a synthetic box, floor, ceiling and four walls."""
    yy,xx=np.mgrid[:480,:640]
    rays=np.stack([(xx+.5-320)/g['focal'],(yy+.5-240)/g['focal'],np.ones_like(xx)],2)
    frames=[]
    for angle in (-30,0,30):
        for tilt in [0,-30]:
            y,p=np.radians(angle),np.radians(tilt)
            s,c,sp,cp=np.sin(y),np.cos(y),np.sin(p),np.cos(p)
            axes=np.array([[s,sp*c,cp*c],[-c,sp*s,cp*s],[0,-cp,sp]])
            x=np.array([0,0,.88])
            d=rays@axes.T
            z=np.min(np.maximum((-np.array([3,3,0])-x)/d,(np.array([3,3,2.8])-x)/d),2)
            t1=(np.array([1.75,-.375,0])-x)/d
            t2=(np.array([2.25,.375,.7])-x)/d
            near=np.minimum(t1,t2).max(2)
            far=np.maximum(t1,t2).min(2)
            z=np.where((near<=far)&(near>0),np.minimum(near,z),z)
            frames.append((x,axes,z.astype(np.float32)))
    return frames


class LocalSectorTest(unittest.TestCase):
    def test_portal_is_temporary(self):
        walls=np.zeros((120,120),bool)
        walls[60,:50]=walls[60,70:]=True
        before=walls.copy()
        self.assertTrue(local._doors(walls)[60,60])
        np.testing.assert_array_equal(before,walls)
        walls[60,40:80]=False
        self.assertFalse(local._doors(walls)[60,60])

    def test_unknown_and_blocked_do_not_pass(self):
        g=geometry()
        v=local._Volume(g,[0.,0.])
        a=np.array([[0.,0.,.75]])
        d=np.array([[1.75,0.,-.25]])
        hit,unknown=v.trace(a,d,g)
        self.assertFalse(hit[0])
        self.assertTrue(unknown[0])
        v.clear[:]=True
        target=np.rint((a[0]+d[0]-v.origin)/local.G).astype(int)
        v.hit[tuple(target)]=True
        self.assertFalse(any(t[0]for t in v.trace(a,d,g)))
        v.hit[tuple(np.rint((a[0]+d[0]/2-v.origin)/local.G).astype(int))]=True
        self.assertTrue(v.trace(a,d,g)[0][0])

    def test_real_zero_data(self):
        dead=(np.array([0.,0.,.88]),np.eye(3),np.zeros((480,640)))
        p,f,r=local.propose(geometry(),[dead],[0.,0.],'x','t','chair',1,0)
        self.assertIsNone(p)
        self.assertEqual(r['observed_surfaces'],0)

    def test_total_angle_wrap_and_disjoint(self):
        g=geometry()
        angles=np.array([175.,179.,-179.,-171.])
        b=np.radians(angles+g['front_yaw_deg'])
        x=g['center']+3*np.stack((np.cos(b),np.sin(b)),axis=1)
        a,arcs=local._arcs(x,g)
        self.assertAlmostEqual(a.max()-a.min(),14.)
        self.assertGreater(len(arcs),1)
        self.assertTrue(all(any(lo<=v<=hi for lo,hi in arcs) for v in a))

    def test_room_route_and_pose(self):
        g=geometry()
        p,free,report=local.propose(g,room(g),[0.,0.],'x','t','chair',1,0)
        self.assertIsNotNone(p,report)
        self.assertEqual(free.shape,(601,601))
        self.assertTrue(json.dumps(report,allow_nan=False))
        self.assertFalse(free[route.cell(g['center']-np.array([.25,0]))])
        for q in p.goals:
            self.assertTrue(route.search(free,route.cell([0,0]),route.cell(q.xy)))
            self.assertIsNotNone(local.aim(g,q.xy))
        self.assertIsNone(local.aim(g,g['center']))
        self.assertEqual(local.aim(g,[0,0])['yaw'],0)

    def test_other_floor_does_not_contribute(self):
        g=geometry()
        frames=[(np.array([0,0,3.88]),np.eye(3),np.ones((480,640)))]
        p,_,r=local.propose(g,frames,[0.,0.],'x','t','chair',1,0)
        self.assertIsNone(p)
        self.assertEqual(r['reason'],'no_floor_frames')
