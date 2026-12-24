from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from ch4_native_guard import protect_native


class Cloud:
    def __init__(self):
        self.last_target_coord = None
        self.closest = np.array([1.5, 0.])

    def has_object(self, target):
        return self.closest is not None

    def get_best_object(self, target, xy):
        self.last_target_coord = self.closest.copy()
        return self.last_target_coord


class NativeGuardTest(unittest.TestCase):
    def setUp(self):
        self.p = SimpleNamespace(
            _object_map=Cloud(), _target_object='couch|sofa', _cur_floor_index=0,
            _obstacle_map=SimpleNamespace(_look_for_downstair_flag=False),
            _observations_cache={'robot_xy': np.zeros(2)}, _climb_stair_over=True,
            _done_initializing=True, mode='explore', _last_object_goal=None,
            invalied_navigation_goal=[], navigation_steps=0, _try_to_navigate_step=0)
        self.rows = []
        self.c = SimpleNamespace(
            policy=self.p, phase='native', t=10, negative=[], boxes=[{}], relax=True,
            log=lambda event, **data: self.rows.append((event, data)))

    def test_first_goal_protected_before_mode_changes_without_writing_map(self):
        self.assertTrue(protect_native(self.c))
        self.assertIsNone(self.p._object_map.last_target_coord)
        self.assertIsNone(self.p._last_object_goal)
        self.assertEqual(self.p.mode, 'explore')
        self.assertFalse(self.c.relax)
        self.assertEqual(self.rows[-1][1]['reason'], 'approach')
        self.assertIsNone(self.rows[-1][1]['progress_m'])

    def test_progress_ignores_goal_drift_and_turns_do_not_break_priority(self):
        self.assertTrue(protect_native(self.c))
        self.p.mode = 'navigate'
        self.p._object_map.closest[0] -= .1
        self.c.t += 1
        self.assertTrue(protect_native(self.c))
        self.assertEqual(self.rows[-1][1]['progress_m'], 0.)
        self.c.t += 1
        self.p._observations_cache['robot_xy'][0] += .25
        self.assertTrue(protect_native(self.c))
        self.assertAlmostEqual(self.rows[-1][1]['progress_m'], .25)
        self.c.t += 1
        self.p._object_map.closest[0] += 1
        self.assertTrue(protect_native(self.c))
        self.assertIsNone(self.rows[-1][1]['progress_m'])
        self.c.t += 1
        self.p._object_map.closest = None
        self.assertFalse(protect_native(self.c))  # stale "navigate" mode

    def test_never_interrupts_inflight_confirmation_or_docking(self):
        for phase in ('plan', 'trip', 'dock'):
            self.c.phase = phase
            self.assertFalse(protect_native(self.c))
        self.assertTrue(self.c.relax)
        self.assertFalse(self.rows)

    def test_return_to_native_for_expired_goal_then_release(self):
        self.p.mode = 'navigate'
        self.p.navigation_steps = 20
        self.p._last_object_goal = self.p._object_map.closest.copy()
        self.assertTrue(protect_native(self.c))
        self.assertEqual(self.rows[-1][1]['reason'], 'near_limit')
        self.assertEqual(self.p.navigation_steps, 20)
        self.p._object_map.closest = None
        self.assertFalse(protect_native(self.c))

    def test_native_veto_and_stairs_do_not_count_as_approach(self):
        self.c.negative = [(self.p._object_map.closest, 0)]
        self.assertFalse(protect_native(self.c))
        self.c.t = 20
        self.assertTrue(protect_native(self.c))
        self.p._climb_stair_over = False
        self.assertFalse(protect_native(self.c))
        self.p._climb_stair_over = True
        self.p._obstacle_map._look_for_downstair_flag = True
        self.assertFalse(protect_native(self.c))
        self.p._obstacle_map._look_for_downstair_flag = False
        self.p._done_initializing = False
        self.assertFalse(protect_native(self.c))

    def test_invalid_region_consumed_only_by_native_policy(self):
        self.p.invalied_navigation_goal = [np.array([1.5, 0.])]
        self.assertTrue(protect_native(self.c))
        self.assertEqual(self.rows[-1][1]['reason'], 'invalid_region')
        self.assertTrue(self.p._object_map.has_object(self.p._target_object))
        self.p.invalied_navigation_goal = [np.array([8., 8.])]
        self.p._try_to_navigate_step = 81
        self.assertTrue(protect_native(self.c))
        self.assertEqual(self.rows[-1][1]['reason'], 'attempt_limit')
