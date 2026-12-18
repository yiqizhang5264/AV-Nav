import unittest
import numpy as np
from scripts.ch4_edge_signals import online,linked_labels,longest_run


class EdgeSignals(unittest.TestCase):
    def test_project(self):
        from scripts.ch4_transfer_view import warped_support
        a=np.zeros((480,640),bool)
        a[100:128,560:600]=True
        self.assertTrue(np.array_equal(warped_support(a,[]),a))
        y,x=np.where(warped_support(a,[3,4]))
        self.assertLess(x.mean(),450)
        self.assertGreater(y.mean(),200)
        with self.assertRaises(ValueError):
            warped_support(a,[1])

    def test_solid_angle(self):
        from scripts.ch4_edge_signals import pixel_solid_angles
        s=pixel_solid_angles()
        self.assertEqual(s.shape,(480,640))
        self.assertTrue((s>0).all())
        self.assertGreater(s[240,320],s[240,0])
        w=np.tan(np.deg2rad(79/2))
        self.assertAlmostEqual(s.sum(),4*np.arctan2(w*w*.75,np.sqrt(1+w*w*(1+.75**2))))

    def test_geometry(self):
        mask=np.zeros((480,640),bool)
        mask[-22:,0:40]=1
        obs=online([0,450,44,479],mask,mask)
        self.assertEqual(obs['actions'],[2,5])
        self.assertTrue(obs['backed'])
        self.assertEqual(online([2,3,638,476],mask,mask)['actions'],[])
        self.assertFalse(online([0,450,44,479],mask,mask&False)['backed'])
        self.assertEqual(longest_run([1,0,1,1,1]),3)
        self.assertEqual(longest_run([0,0,0]),0)

    def test_same_instance_across_seam(self):
        w=np.zeros((24,32),int)
        w[8:12,4:13]=3
        n=w[6:18,8:24].copy()
        self.assertTrue(linked_labels(n,w,3,n==3,['left'])['linked_box'])
        self.assertFalse(linked_labels(n,w,3,n==3,['top'])['linked_box'])
        self.assertFalse(linked_labels(n,w,3,n==8,['left'])['linked_box'])
        w[:,7]=4
        self.assertFalse(linked_labels(n,w,3,n==3,['left'])['linked_any'])
