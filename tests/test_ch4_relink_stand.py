"""Synthetic regression tests for the route and depth gates of local docking."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import ch4_relink_stand as stand


class StandOptions(unittest.TestCase):
    def setUp(self):
        self.xy = np.zeros(2)
        self.grid = np.ones((stand.route.N, stand.route.N), bool)
        self.stands = np.array([[0., 0.], [.25, 0.]])
        self.hist = np.array([[.88, 0., .4], [.94, .02, .6], [.96, -.03, .5]])
        self.shared = np.array([[.92, 0., .42], [.96, 0., .52], [1., 0., .62]])

    def options(self, *, yaw=0, edges=(), remaining=16):
        return stand.options(self.grid, self.stands, self.xy, yaw,
                             (self.hist, self.shared), edges, remaining)

    def test_both_endpoints_must_have_standing_certificates(self):
        for indices in ([], [0], [1]):
            self.stands = np.array([[0., 0.], [.25, 0.]])[indices]
            self.assertEqual(self.options(), [])
        self.stands = np.array([[0., 0.], [.25, .035]])
        self.assertEqual(len(self.options()), 1)
        self.stands[1, 1] = .037
        self.assertEqual(self.options(), [])

    def test_cannot_jump_over_blocked_path_between_certified_ends(self):
        self.assertEqual(len(self.options()), 1)
        self.grid[stand.route.cell([.15, 0.])] = False
        self.assertEqual(self.options(), [])

    def test_stall_is_local_to_the_measured_origin_and_heading(self):
        edges = [(np.array([.01, .01]), 179.)]
        self.assertTrue(stand.blocked(edges, self.xy, -179.))
        self.assertFalse(stand.blocked(edges, self.xy, -151.))
        self.assertFalse(stand.blocked(edges, np.array([.25, 0.]), -179.))

    def test_directed_stall_preserves_neighbouring_actions(self):
        side = .25 * stand.unit(30.)
        self.stands = np.vstack((self.stands, side))
        direct, other = self.options()
        self.assertEqual(direct['angle'], 0.)
        self.assertGreater(direct['value'], other['value'])
        choices = self.options(edges=[(self.xy, 0.)])
        self.assertEqual([r['angle'] for r in choices], [30.])
        np.testing.assert_allclose(choices[0]['end'], side)
        self.assertTrue(self.grid.all())
        self.assertEqual(self.options(edges=[(self.xy, 0.), (self.xy, 30.)]), [])

    def test_one_cloud_outside_stand_interval_is_enough_to_reject(self):
        for distance in (.31, .89):
            bad = np.array([[.25 + distance, 0., .45]])
            good = self.hist
            for self.hist, self.shared in ((good, bad), (bad, good)):
                self.assertEqual(self.options(), [])
            self.hist = good

    def test_progress_must_extend_to_both_clouds(self):
        # The nearest sample improves, but the majority moves farther away.
        ambiguous = np.array([[.70, 0., .51], [-.83, 0., .54], [-.84, 0., .50]])
        initial = stand.score(self.xy, (ambiguous,))
        after = stand.score(self.stands[1], (ambiguous,))
        self.assertLess(after[0, 0], initial[0, 0])
        self.assertGreater(after[0, 1], initial[0, 1])
        good = self.hist
        for self.hist, self.shared in ((good, ambiguous), (ambiguous, good)):
            self.assertEqual(self.options(), [])

    def test_median_gain_cannot_override_receding_near_surface(self):
        self.hist = np.array([[-.40, 0., .41], [.99, 0., .54], [1., 0., .52]])
        self.assertEqual(self.options(), [])

    def test_budget_reserves_turns_forward_alignment_and_stop(self):
        self.assertEqual(self.options(remaining=1), [])
        self.assertEqual(self.options(remaining=2)[0]['cost'], 2)
        self.assertEqual(self.options(yaw=30, remaining=2), [])
        self.assertEqual(self.options(yaw=30, remaining=3)[0]['cost'], 3)
        self.stands[1] = .25 * stand.unit(30.)
        self.assertEqual(self.options(remaining=3), [])
        self.assertEqual(self.options(remaining=4)[0]['cost'], 4)


class SweptBody(unittest.TestCase):
    @staticmethod
    def frame(pitch, column=320, distance=.60):
        # Camera coordinates: right, down, optical axis. Positive pitch points down.
        c, s = stand.unit(pitch)
        axes = np.array([[0., -s, c], [1., 0., 0.], [0., -c, -s]])
        depth = np.full((480, 640), 5.)
        depth[240, column] = distance
        return np.array([0., 0., .88]), axes, depth

    def test_swept_body_veto_depends_on_direction_and_lateral_clearance(self):
        frame = self.frame(60.)
        self.assertFalse(stand.body_clear(frame, 320., 0.))
        self.assertTrue(stand.body_clear(frame, 320., 90.))
        self.assertTrue(stand.body_clear(self.frame(60., column=464), 320., 0.))

    def test_points_above_or_below_body_do_not_block_step(self):
        self.assertTrue(stand.body_clear(self.frame(-60.), 320., 0.))
        self.assertTrue(stand.body_clear(self.frame(75., distance=1.), 320., 0.))


if __name__ == '__main__':
    unittest.main()
