import unittest

import numpy as np

from research.chapter4.gp_camera_control import oriented_scan, rays


class ProbabilityCameraTest(unittest.TestCase):
    def test_reachable_camera_frame(self):
        center = np.array([0., 0., -1.])
        stay = rays([], center, 2)
        moved = rays([3, 1], center, 2)
        np.testing.assert_allclose(stay[0, 0, :3], [0., 0., 2.])
        np.testing.assert_allclose(moved[0, 0, :3], [.25, 0., 2 - .5 * np.cos(np.pi/6)])
        np.testing.assert_allclose(moved[23:25, 31:33, 3:].mean(axis=(0,1)),
                                   [.5, 0., -np.cos(np.pi/6)], atol=1.e-6)
        np.testing.assert_allclose(rays([2], center, 2)[23:25, 31:33, 3:].mean(axis=(0,1)),
                                   [-.5, 0., -np.cos(np.pi/6)], atol=1.e-6)

    def test_depth_mask_and_outward_orientation(self):
        depth = np.ones((32, 40), dtype=np.float32)
        mask = np.zeros_like(depth, dtype=bool)
        mask[5:23, 4:36] = True
        p, n = oriented_scan(depth, mask)
        self.assertGreater(len(p), 10)
        np.testing.assert_allclose(p[:, 2], -1.)
        np.testing.assert_allclose(n[:, 2], 1.)
        p, n = oriented_scan(depth * 0., mask)
        self.assertEqual(p.shape, (0, 3))
        self.assertEqual(n.shape, (0, 3))
