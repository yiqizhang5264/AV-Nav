import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_occlusion as oc
from ch4_live_signal import LiveSignal


class OcclusionTests(unittest.TestCase):
    def setUp(self):
        self.mask=np.zeros((480,640),bool)
        self.mask[200:240,320:350]=True
        self.depth=np.full(self.mask.shape,4.)
        self.depth[:,300:320]=2.

    def test_sides(self):
        for flip in [1,-1]:
            cue=oc.boundary(self.mask[:,::flip],self.depth[:,::flip],400)
            self.assertEqual(cue['sign'],flip)
            self.assertAlmostEqual(cue['nominal_px'],25.)
            pose=(np.zeros(3),np.eye(3),None)
            self.assertAlmostEqual(oc.reveal(cue,pose,np.array([flip*.25,0]),400),25.)
            self.assertLess(oc.reveal(cue,pose,np.array([-flip*.25,0]),400),0)

    def test_invalid_depth_or_background(self):
        for z in [0.,.5,3.95,4.,4.5,5.,np.nan]:
            self.depth[:,300:320]=z
            self.assertIsNone(oc.boundary(self.mask,self.depth,400))

    def test_no_short_or_internal_relief(self):
        self.depth[:200]=4
        self.depth[240:]=4
        self.assertIsNone(oc.boundary(self.mask,self.depth,400))
        self.depth[:235]=4
        self.depth[240:,:320]=2
        self.assertIsNone(oc.boundary(self.mask,self.depth,400))

    def test_no_semantic_override(self):
        s=oc.Signal.__new__(oc.Signal)
        s.threshold=.8
        r=dict(sam=True,score=.5)
        self.assertIsNone(s.interior_cue(r,self.mask,self.depth))
        s.enabled=True
        self.assertEqual(s.interior_cue(r,self.mask,self.depth)['actions'],[])
        self.assertIsNone(s.interior_cue(dict(r,score=.9),self.mask,self.depth))
        self.assertIsNone(s.interior_cue(dict(r,sam=False),self.mask,self.depth))
        self.assertIsNone(LiveSignal.interior_cue)

    def test_occluder_not_assigned_to_target(self):
        raw=self.mask.copy()
        raw[200:240,310:320]=True
        box=dict(mask=raw,box=[310,200,350,240])
        surface=oc.signal._surface((np.zeros(3),np.eye(3),self.depth),box)
        np.testing.assert_array_equal(surface,self.mask)
        self.assertEqual(oc.boundary(surface,self.depth,400)['side'],'left')

    def test_stalled_motion_is_local_and_never_opens_a_cell(self):
        grid=np.ones((601,601),bool)
        grid[0,:]=False
        x=np.zeros(2)
        goal=np.array([2.,1.])
        old=grid.copy()
        oc.veto_stalls(grid,[(goal,None)],x)
        np.testing.assert_array_equal(old,grid)
        oc.veto_stalls(grid,[(goal,(x,0.))],x)
        self.assertFalse(np.any(grid & ~old))
        self.assertFalse(oc.live.route.clear(grid,x,np.array([.25,0.])))
        self.assertTrue(oc.live.route.clear(grid,x,np.array([0.,.25])))
        self.assertTrue(grid[oc.live.route.cell(x)])
