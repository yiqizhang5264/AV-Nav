import unittest
import math

import numpy as np
from scripts.oa_score import orientation, paired, recenter, rotation_error, score, stress, wrap, yaw


class OrientTests(unittest.TestCase):
    def test_angles(self):
        for heading in [-160,-90,0,30,145]:
            for azimuth in [0,35,90,219,359]:
                for pitch in [-30,0,30]:
                    got=yaw([azimuth,-pitch,0],[heading,pitch])
                    self.assertAlmostEqual(wrap(got-heading-180+azimuth),0,places=7)
        self.assertAlmostEqual(yaw([90,0,0],[0,0]),90)
        self.assertAlmostEqual(yaw([270,0,0],[0,0]),-90)
        self.assertIsNone(yaw([0,90,0],[0,0]))

    def test_v1_projected_front_matches_v2(self):
        rng=np.random.default_rng(22)
        for _ in range(100):
            a,e,r=rng.uniform([-180,-90,-180],[180,90,180])
            phi,theta,gamma=np.radians([a,e,-r])
            right=-np.sin(phi)*np.cos(gamma)-np.cos(phi)*np.sin(theta)*np.sin(gamma)
            up=np.sin(phi)*np.sin(gamma)-np.cos(phi)*np.sin(theta)*np.cos(gamma)
            np.testing.assert_allclose(orientation(a,e,r)[1:,0],[right,up],atol=1e-10)

    def test_recenter(self):
        np.testing.assert_allclose(recenter([0,0,639,479]),np.eye(3))
        J=recenter([0,260,118,478])
        np.testing.assert_allclose(J.T@J,np.eye(3),atol=1e-10)
        self.assertAlmostEqual(np.linalg.det(J),1)
        self.assertAlmostEqual(math.degrees(math.atan2(J[1,0],J[0,0])),33.864,delta=.01)

    def test_strict_no_symmetry_shortcut(self):
        p=dict(azi=180,ele=0,roll=0,flag=2,defined=True)
        m=score(dict(group='sun',label=0,angles=[0,0,0]),p)
        self.assertEqual(m['err'],180)
        self.assertFalse(m['ok'])
        self.assertEqual(rotation_error([0,0,0],[180,0,0]),180)
        self.assertFalse(score(dict(group='coco',label=0),p)['ok'])
        self.assertFalse(score(dict(group='coco',label=8),p)['ok'])
        self.assertTrue(score(dict(group='coco',label=8),dict(p,defined=False))['ok'])
        self.assertTrue(score(dict(group='coco',label=0),dict(p,azi=338))['ok'])

    def test_do_not_exclude_undefined(self):
        p=dict(azi=180,ele=0,roll=0,flag=0,defined=False)
        a=dict(group='hm',pose=[0,0],box=[0,0,639,479],label=0,target_pixels=10)
        self.assertTrue(score(a,p)['ok'])
        self.assertNotIn('ok',score(dict(a,target_pixels=0),p))
        m=paired([dict(group='hm',v1=score(a,p),v2=score(a,dict(p,azi=270)))])
        self.assertEqual((m['only_v1'],m['v1']['defined'],m['v1']['ok_defined']),(1,0,0))

    def test_stress_pairs(self):
        q=[dict(uid='x',cut=c,category='chair',v1=dict(ok=c=='raw'),v2=dict(ok=True))
           for c in ['raw','left','right']]
        out=stress(q)
        self.assertEqual(out['n'],1)
        self.assertEqual(out['half_delta_pp_ci'],[100.,100.])
        self.assertEqual(out['v1']['mean_pct'],[100.,0.,0.,100.])
