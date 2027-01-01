"""Interruption must be justified by a fresh, committed native target."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from ch4_interrupt_live import assess


class Map:
    def __init__(self, cloud):
        self.clouds = {'chair': cloud.copy()}
        self.goal = cloud[0, :2].copy()
        self.last_target_coord = None

    def has_object(self, target):
        return target in self.clouds and len(self.clouds[target]) > 0

    def get_target_cloud(self, target):
        return self.clouds[target].copy()

    def get_best_object(self, target, xy):
        self.last_target_coord = self.goal.copy()
        return self.last_target_coord


class InterruptTest(unittest.TestCase):
    def setUp(self):
        y, z = np.indices((6, 5)).reshape(2, -1)
        self.cloud = np.column_stack((2 + 0*y, y*.06, .5 + z*.06, np.ones(len(y))))
        self.mask = np.ones((8, 8), bool)
        self.m = Map(self.cloud)
        floor = NS(_look_for_downstair_flag=False)
        self.p = NS(_object_map=self.m, _target_object='chair', _cur_floor_index=0,
                    _obstacle_map=floor, _observations_cache={'robot_xy': np.zeros(2)},
                    _climb_stair_over=True, _done_initializing=True, mode='sector_trip',
                    _last_object_goal=None, invalied_navigation_goal=[],
                    navigation_steps=0, _try_to_navigate_step=0,
                    _interrupt_writes=[(self.m, 'chair', self.mask.copy(), self.cloud)])
        self.c = NS(policy=self.p, phase='trip', floor=floor, t=40, negative=[],
                    _pending_reconciliation=None, boxes=[dict(mask=self.mask)],
                    bank=[dict(idx=0, t=40, vote='yes')])

    def test_preview_never_commits_the_native_goal(self):
        for phase in ('plan', 'trip', 'repair'):
            self.c.phase = phase
            self.assertTrue(assess(self.c)['allow'])
            self.assertIsNone(self.m.last_target_coord)
        for phase in ('native', 'dock'):
            self.c.phase = phase
            self.assertFalse(assess(self.c)['allow'])

    def test_only_current_affirmative_counts(self):
        for t, vote in [(39, 'yes'), (40, 'no'), (40, 'unknown')]:
            self.c.bank = [dict(idx=0, t=t, vote=vote)]
            self.assertFalse(assess(self.c)['allow'])

    def test_separate_current_and_committed_masks(self):
        self.mask[0] = False
        self.assertFalse(assess(self.c)['allow'])

    def test_ambiguous_binding_never_interrupts(self):
        self.c.boxes.append(dict(mask=self.mask.copy()))
        self.assertFalse(assess(self.c)['allow'])
        self.c.boxes.pop()
        self.p._interrupt_writes *= 2
        self.assertFalse(assess(self.c)['allow'])

    def test_many_duplicate_samples_supply_only_one_cell(self):
        self.cloud[:] = self.cloud[0]
        self.m.clouds['chair'] = self.cloud.copy()
        self.assertFalse(assess(self.c)['allow'])

    def test_sufficient_surface_and_small_goal_offset(self):
        self.m.clouds['chair'] = self.cloud[:24].copy()
        self.m.goal[0] += .079
        self.assertTrue(assess(self.c)['allow'])
        self.m.goal[0] += .002
        self.assertFalse(assess(self.c)['allow'])

    def test_no_transfer_via_an_old_map_or_other_category(self):
        for m, name in [(Map(self.cloud), 'chair'), (self.m, 'bed')]:
            self.p._interrupt_writes = [(m, name, self.mask, self.cloud)]
            self.assertFalse(assess(self.c)['allow'])
        self.p._interrupt_writes = []
        self.assertFalse(assess(self.c)['allow'])

    def test_rejected_and_pruned_samples_do_not_count(self):
        self.m.clouds['chair'] = self.cloud[:23].copy()
        self.assertFalse(assess(self.c)['allow'])
        self.m.clouds['chair'] = self.cloud.copy()
        self.cloud[:, 3] = .4
        self.assertFalse(assess(self.c)['allow'])

    def test_a_nearby_but_different_cloud_cannot_replace_deleted_samples(self):
        self.m.clouds['chair'][:, 2] += .01
        self.assertFalse(assess(self.c)['allow'])

    def test_unrelated_native_goal(self):
        self.m.goal = np.array([3., 0.])
        self.assertFalse(assess(self.c)['allow'])

    def test_pending_conflict_and_current_veto_block_transfer(self):
        self.c._pending_reconciliation = {'trace': {'t': 37}}
        self.assertFalse(assess(self.c)['allow'])
        self.c._pending_reconciliation = None
        self.c.negative = [(self.m.goal, 36)]
        self.assertFalse(assess(self.c)['allow'])
        self.c.negative = []
        self.p.invalied_navigation_goal = [self.m.goal]
        self.assertFalse(assess(self.c)['allow'])

    def test_during_initialization_or_stairs(self):
        self.p._done_initializing = False
        self.assertFalse(assess(self.c)['allow'])
        self.p._done_initializing = True
        self.p._climb_stair_over = False
        self.assertFalse(assess(self.c)['allow'])
        self.p._climb_stair_over = True
        self.c.floor._look_for_downstair_flag = True
        self.assertFalse(assess(self.c)['allow'])

    def test_same_step_native_owns_action_even_when_head_is_tilted(self):
        from ch4_interrupt_live import Controller
        events = []
        fake = Controller.__new__(Controller)
        fake.__dict__.update(vars(self.c), pitch=30, track='x', lineage=set(),
                             points=self.cloud[:,:3], frames=[], shelved={}, round=1, xy=np.zeros(2), g={'center': np.array([5., 7.])})
        fake.log = lambda key, **detail: events.append(key)
        self.assertIsNone(fake.decide())
        self.assertFalse(fake.relax)
        self.assertEqual(fake.phase, 'native')
        self.assertIn('x', fake.shelved)
        self.assertIn('native_guard', events)
        self.assertIn('observation_interrupt', events)
        self.assertIsNone(self.m.last_target_coord)

    def test_actual_append_only_and_method_restored(self):
        from ch4_interrupt_live import capture
        def write(label, depth, mask):
            self.m.clouds[label] = np.concatenate((self.m.clouds[label], self.cloud))
        self.m.update_map = write
        @capture
        def update(p, allow):
            if allow:
                p._object_map.update_map('chair', None, self.mask)
        update(self.p, True)
        self.assertIs(self.m.update_map, write)
        self.assertEqual(len(self.p._interrupt_writes), 1)
        np.testing.assert_array_equal(self.p._interrupt_writes[0][-1], self.cloud)
        update(self.p, False)
        self.assertFalse(self.p._interrupt_writes)
