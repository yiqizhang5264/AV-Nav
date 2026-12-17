import unittest,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_surface_support as ss

class SupportTests(unittest.TestCase):
    def test_visibility(self):
        d=np.ones((2,3))
        d[0,1]=np.nan
        q=[[0,0,1],[1,0,1],[2,1,2],[3,0,1],[0,-.1,1],[2.5,1.5,1.05]]
        np.testing.assert_array_equal(ss.depth_agreement(q,d)[0],[0,5])

    def test_deactivate_and_restore(self):
        s=ss.SurfaceSupport()
        d=np.ones((1,3))
        q=np.array([[0,0,1],[1,0,1],[2,0,1]])
        m=np.ones_like(d,bool)
        empty=np.empty((0,3))
        s.observe(1,q,empty,d,m,trusted=True)
        # element 2 is occluded and 3 is unknown
        s.observe(2,empty,q,d*[[1,2,1]],~m,trusted=True,background=[[1,1,0]])
        np.testing.assert_array_equal(s.active,[False,True,True])
        np.testing.assert_allclose(s.score,[.5,2/3,2/3])
        self.assertFalse(s.observe('uncertain',q,q,d,m,trusted=False))
        with self.assertRaises(ValueError):s.observe(2,empty,q,d,m,trusted=True)
        s.observe(3,empty,q,d,m,trusted=True)
        self.assertTrue(s.active.all())

    def test_prompts(self):
        d=np.ones((1,5))
        xy,lb=ss.prompt_points([[0,0,1],[0,0,1],[1,0,1],[2,0,1],[3,0,2],[4,0,1]],d,[1,-1,1,-1,1,0])
        np.testing.assert_array_equal(xy,[[1,0],[2,0]])
        np.testing.assert_array_equal(lb,[1,0])
