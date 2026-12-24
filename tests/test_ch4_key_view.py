import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ch4_key_view import Controller, key_check, route, oc
from ch4_sector_live import check_shot


class KeyViewTests(unittest.TestCase):
    def test_short_move_masks_only_from_actual_pose(self):
        c=Controller.__new__(Controller)
        c.phase,c.mode,c.t,c.yaw='trip','stable_route',11,0.
        c.xy=np.array([.17,0.])
        c.last_forward=(10,np.zeros(2))
        c.stalled=[]
        c.log=lambda *a,**kw:None
        self.assertIsNone(c.motor([1.,0.],0.,None))
        self.assertEqual(len(c.stalled),1)
        grid=np.ones((route.N,route.N),bool)
        oc.veto_stalls(grid,c.stalled,c.xy)
        self.assertFalse(route.clear(grid,c.xy,c.xy+[.25,0.]))
        self.assertTrue(route.clear(grid,c.xy,[0.,0.]))

    def setUp(self):
        # Camera looks along world +X. Four disjoint patches lie 2 m in front.
        self.f = 400.0
        self.pose = np.array([0.0, 0.0, 0.88])
        self.axes = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
        self.depth = np.full((480, 640), 2.0)
        offsets = np.r_[-80:-30:5, 35:85:5]
        x, y = np.meshgrid(offsets, offsets)
        camera = np.column_stack((x.ravel() + 0.5, y.ravel() + 0.5,
                                  np.full(x.size, self.f))) * (2.0 / self.f)
        self.points = self.pose + camera @ self.axes.T

    def check(self, expected):
        frame = self.pose, self.axes, self.depth
        result = key_check(frame, self.points, self.f)
        self.assertIs(result["valid"], expected)
        self.assertEqual(result["legacy"], check_shot(frame, self.points, self.f))
        return result["legacy"]

    def test_unrelated_side_obstacles_and_missing_depth(self):
        self.assertTrue(self.check(True)["valid"])
        for side in (slice(0, 32), slice(608, 640)):
            for depth in (0.6, 0.0, np.nan):
                with self.subTest(side=side, depth=depth):
                    self.depth.fill(2.0)
                    self.depth[:, side] = depth
                    self.assertFalse(self.check(True)["valid"])

    def test_occluding_a_target_half_rejects_despite_global_support(self):
        for half in (np.s_[:, :320], np.s_[:, 320:], np.s_[:240, :], np.s_[240:, :]):
            with self.subTest(half=half):
                self.depth.fill(2.0)
                self.depth[half] = 1.0
                legacy = self.check(False)
                self.assertAlmostEqual(legacy["supported"], 0.5)

    def test_support_thresholds_inclusive(self):
        # Keep 2 of 10 rows above the horizontal median, 3 of 10 below.
        # Thus 20% upper support, 30% lower and 25% overall.
        self.depth[150:330, 230:410] = 3.0
        self.depth[160:170, 230:410] = 2.0
        self.depth[275:290, 230:410] = 2.0
        self.assertEqual(self.check(True)["supported"], 0.25)
        self.depth[275, 240] = 3.0
        self.assertLess(self.check(False)["supported"], 0.25)
        # Restore ample lower support but drop one upper sample below 20%.
        self.depth[275:330, 230:410] = 2.0
        self.depth[160, 240] = 3.0
        self.assertGreater(self.check(False)["supported"], 0.25)

    def test_truncation_rejects_even_with_other_patches_visible(self):
        self.points[0, 1] = 1.8
        legacy = self.check(False)
        self.assertGreater(legacy["supported"], 0.95)
        self.assertLess(legacy["in_frame"], 1.0)

    def test_missing_target_depth_rejects(self):
        for value in (0.0, np.nan):
            with self.subTest(value=value):
                self.depth[150:330, 230:410] = value
                self.assertEqual(self.check(False)["supported"], 0.0)
