import unittest
import numpy as np
from test_ch4_local_sector import geometry, room, local
from ch4_floor_region import ground_patch, sight_regions
import ch4_occlusion as oc


class FloorRegion(unittest.TestCase):
    def patch(self, z, walked, body=None):
        x, y = np.nonzero(np.isfinite(z))
        report = {}
        a = ground_patch([np.c_[x, y, z[x,y]]], walked,
                         np.zeros_like(walked) if body is None else body, .05, .18, report)
        return a, report['ground']

    def test_witnessed_sheet_separated_platform_and_hole(self):
        z = np.full((32,32), -.115)
        walked = np.zeros_like(z,bool)
        walked[4:10,4:10] = True
        z[:,20:22] = np.nan
        z[12:17,12:17] = -.21
        body = np.zeros_like(walked)
        body[8,7] = True
        mask, info = self.patch(z, walked, body)
        self.assertTrue(mask[18,10])
        self.assertFalse(mask[8,7])
        self.assertFalse(mask[14,14])
        self.assertFalse(mask[:,20:].any())
        self.assertAlmostEqual(info['offset_m'], -.115)

    def test_insufficient_or_conflicting_or_nominal_anchors(self):
        walked = np.zeros((30,30),bool)
        z = np.full(walked.shape,-.08)
        self.assertFalse(self.patch(z, walked)[0].any())
        walked[10:20,10:20] = True
        z[15:] = -.20
        self.assertEqual(self.patch(z, walked)[1]['status'],'conflicting_levels')
        self.assertEqual(self.patch(z*0, walked)[1]['status'],'nominal')

    def test_wall_unknown_and_standing_independence(self):
        g = geometry()
        v = local._Volume(g,[0.,0.])
        v.clear[:] = True
        n = v.n
        # Two opposing regions. The nearer one is behind a wall.
        split = np.zeros(v.floor.shape,int)
        split[n-45:n-28,n-9:n+9] = 1
        split[n+12:n+21,n-7:n+7] = 2
        v.hit[n+9,:,:] = True
        v.clear[v.hit] = False
        def choose():
            report = {}
            rid, visible = sight_regions(v, g, split>0,split,np.array([n-40,n]),
                                        [0.,0.],split==2,report,.05,.18,4.5)
            return rid,visible,report['instance_regions']
        rid, allowed, stats = choose()
        self.assertEqual(rid,1)
        self.assertEqual(stats['1']['usable'],0)
        self.assertEqual(stats['2']['blocked'],int((split==2).sum()))
        self.assertFalse(allowed[split==2].any())
        v.hit[:] = False
        self.assertEqual(choose()[2]['2']['unknown'],int((split==2).sum()))
        v.clear[:] = False
        self.assertEqual(choose()[0],0)
        v.clear[:] = True
        self.assertTrue(choose()[1][split==2].all())
        del g['surface']
        self.assertFalse(choose()[1].any())

    def test_opt_in_preserves_route_and_needs_observed_surface(self):
        self.assertFalse(oc.MeasuredController.local_floor)
        self.assertTrue(oc.GroundedController.ray_regions and oc.GroundedController.consider_measured)
        g = geometry()
        frames = room(g)
        def plan(**kw):
            return local.propose(g,frames,[0.,0.],'u','i','chair',1,1,regional=True,**kw)
        p,road,old = plan()
        q,test,new = plan(local_floor=True,ray_regions=True)
        self.assertTrue(q and p)
        self.assertTrue(np.array_equal(road,test))
        self.assertNotIn('ground',old)
        self.assertIn('ground',new)
        self.assertNotEqual(new['preferred_region'],0)
        del g['surface']
        self.assertIsNone(plan(local_floor=True,ray_regions=True)[0])
