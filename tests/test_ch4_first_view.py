import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_first_view as fv


class FirstView(unittest.TestCase):
    def setUp(self):
        self.g=dict(center=np.array([0.,0.]),height=.88,size=[1.6,.8,.8],
                    tangent=[0.,1.],front=[1.,0.],bottom_z_m=0.,focal=388.)
        self.cam=np.array([-2.,0.,.88])
        self.d=np.array([[1.,0.,-.16],[1.,0.,-.14],[1.,0.,0.]])
        self.view=dict(xy=[-2.,0.],yaw=0.,pitch=0.,actions=[1],margin=.1)
        self.pts=np.array([[-.4,0.,.6],[-.4,0.,.65]])
        self.hist=[np.array([-2.,1.,.88])]
        self.vol=fv.room._Volume(self.g,self.cam[:2])

    def test_symmetric_box_has_zero_discriminating_rays(self):
        p,q=fv.compare(self.g,self.cam,self.d,None)
        self.assertFalse(fv.distinct(p,q).any())

    def test_sign_swap_keeps_discriminative_support(self):
        p,q=fv.compare(self.g,self.cam,self.d,(.5,.2))
        a,b=fv.compare(dict(self.g,front=[-1.,0.]),self.cam,self.d,(.5,.2))
        np.testing.assert_allclose(p,b)
        np.testing.assert_allclose(q,a)
        self.assertTrue(fv.distinct(p,q).any())

    def score(self,history):
        return fv.evaluate(self.view,self.g,self.vol,history,self.pts,fv.PROFILES)

    def test_invisible_rays_and_repeated_positions(self):
        row=self.score(self.hist)
        self.assertEqual(row['direct_support'],0)
        self.assertIsNone(fv.select([row])[0])
        self.vol.clear[:]=True
        self.assertGreater(self.score(self.hist)['score'],0)
        self.assertIsNone(fv.select([self.score([self.cam])])[0])
        wall=round((-1.-self.vol.origin[0])/fv.G)
        self.vol.hit[wall,:,:]=True
        self.assertEqual(self.score(self.hist)['score'],0)

    def test_no_path_and_lattice_endpoint(self):
        self.assertIsNone(fv.select([])[0])
        cells=np.zeros(fv.room.FULL,bool)
        cells[fv.route.cell([0,0])]=True
        for xy,h,actions in fv.reachable(cells,[0,0],0,5):
            np.testing.assert_allclose(xy,[0.,0.])
            self.assertNotIn(1,actions)

    def test_room_coordinates_and_path_grid_share_an_origin(self):
        # Only one forward step is possible. The start is outside the candidate room.
        cells=np.ones(fv.room.FULL,bool)
        self.vol.clear[:]=True
        g=dict(self.g,surface=self.pts)
        v=fv.poses(cells,g,self.vol,[-2.25,0.],0,np.array([[-2.,0.]]),3)
        self.assertTrue(v)
        self.assertEqual(v[0]['actions'][0],1)
        np.testing.assert_allclose(v[0]['xy'],[-2.,0.])

    def test_no_false_gain_from_centered_silhouette_or_small_difference(self):
        np.testing.assert_array_equal(fv.distinct(np.array([1,1,1.,.3]),np.array([1.08,np.inf,1.2,.9])),
                                      [False,False,True,False])
    def test_only_nearest_anchor_per_bin(self):
        ids,z=fv.anchors(self.view,388,np.array([[3.,0,0],[2.,0,0],[-1.,0,0]]))
        self.assertEqual(list(ids),[1])
