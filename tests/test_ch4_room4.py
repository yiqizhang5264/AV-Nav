"""Synthetic geometry only. No scene- or goal-dependent decisions."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_room4_core as core
import ch4_room4_live as live


class Map:
    def __init__(self):
        self.pixels_per_meter = 20
        self._map = np.zeros((220, 220), bool)
        self.explored_area = ~self._map
        self._navigable_map = ~self._map
        self._navigable_kernel = np.ones((7, 7))
    def _xy_to_px(self, pts):
        return 110 + np.rint(pts[:,::-1] * [-20, 20]).astype(int)


class Room(unittest.TestCase):
    def test_scale_and_height_votes(self):
        xy, v = core.columns(np.array([[0., 0., 1.], [0., 0., 1.5], [1., 0., 1.5]]),
                      np.array([[1,1,0], [2,2,2], [0,0,0]]),
                      np.array([[0,0], [1,0], [0,1]]), np.eye(2), .15)
        np.testing.assert_allclose(xy, [[0,0]])
        np.testing.assert_allclose(v, [[.5,.5]])

    def test_extend_without_mutating_prior(self):
        names = ['alpha','Beta']
        labels, idx, w = core.vocabulary(names, ['BETA','gamma'], [2.,1.])
        self.assertEqual(names, ['alpha','Beta'])
        self.assertEqual(labels, names + ['gamma'])
        self.assertEqual(idx, [1])
        np.testing.assert_allclose(w, [0,2/3,1/3])

    def test_floor_wall_and_unknown(self):
        grid = Map()
        cols = np.array([[1.,0.], [2.,0.], [-2.,0.], [0.,3.]])
        def apply(yaw):
            return core.region(np.zeros(2),yaw,grid,cols,np.eye(4),np.array([0,1,0,0]),.15)
        self.assertEqual(apply(0)['support'],2)
        self.assertGreater(apply(0)['relevance'],0)
        self.assertEqual(apply(np.pi/2)['distribution'],[0.,0.,0.,1.])
        grid._map[130,:] = True
        grid._navigable_map[127:134,:] = False
        grid.explored_area[127:134,:] = False
        self.assertEqual(apply(0)['support'],1)
        self.assertEqual(apply(0)['relevance'],0.)
        grid.explored_area[:] = False
        self.assertEqual(apply(0)['support'],0)

    def test_hold_and_release(self):
        pts = np.array([[3.,0.],[1.,3.]])
        grid = Map()
        lock = core.Commitment()
        step = lambda t, g=grid, p=pts: lock.choose(t,g,np.zeros(2),p,int(t>0),[],lambda pt:False)
        self.assertEqual(step(0),(0,'new'))
        for t in range(1,6):
            self.assertEqual(step(t),(0,'retained'))
        self.assertEqual(step(6),(1,'no_progress'))
        self.assertEqual(step(9),(1,'interrupted'))
        self.assertEqual(step(10,Map()),(1,'interrupted'))

    def test_no_resurrection_and_bounded(self):
        floor = Map()
        pts = np.array([[6.,0.],[1.,3.]])
        lock = core.Commitment()
        for t in range(13):
            j, reason = lock.choose(t,floor,np.array([.25*t,0]),pts,int(t>0),[],lambda pt:False)
            self.assertEqual(j,int(t==12))
        self.assertEqual(reason,'expired')
        self.assertEqual(lock.choose(13,floor,np.zeros(2),pts[:1],0,[],lambda pt:False)[1],
                         'frontier_gone')

    def test_orthogonal_factors(self):
        grid = Map()
        pts = np.array([[0.,0.], [1.,1.]])
        gains = {tuple(pt):[10,2,8,0] for pt in pts}
        raw = np.array([10.,10.])
        p = SimpleNamespace(_observations_cache=dict(robot_xy=np.zeros(2),robot_height=0.),
                            _num_steps=0,_target_object='object',_obstacle_map=grid,_cur_floor_index=0)
        state = (['x'],np.ones(1),.15,np.array([[1.,0.]]),np.ones((1,1)))
        for arm in 'ABCD':
            trial = live.Trial(arm, None)
            with patch.object(live,'room_state', return_value=state):
                v = trial.rank(p,pts,raw,gains)
            self.assertEqual(v[0]>v[1], arm in 'BD')
            self.assertEqual(trial.hold, arm in 'CD')
            np.testing.assert_array_equal(raw,[10,10])
