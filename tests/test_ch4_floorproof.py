import unittest
from unittest.mock import Mock
from types import SimpleNamespace as NS
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_floorproof as f
import ch4_floorproof_run as launch


class Admission(unittest.TestCase):
    def test_protect_other_queues(self):
        p1={'gpu':3,'stage':'running'}
        cards={0:(18000,0),3:(24576,0)}
        self.assertTrue(launch.idle_gap(cards,p1))
        self.assertFalse(launch.idle_gap(cards,{'gpu':0,'stage':'running'}))
        self.assertFalse(launch.idle_gap(cards,{'gpu':3,'stage':'waiting_resources'}))
        cards[0]=(19456,0)
        self.assertFalse(launch.idle_gap(cards,p1))
        cards[0]=cards[3]=(18000,0)
        self.assertFalse(launch.idle_gap(cards,p1))

    def test_pre_and_post_vision_gates(self):
        self.assertTrue(launch.eligible(15570,5,0,30))
        self.assertTrue(launch.eligible(10453,5,5117,30))
        self.assertFalse(launch.eligible(10700,5,4523,30))
        self.assertFalse(launch.eligible(15700,16,0,30))
        self.assertFalse(launch.eligible(15872,0,0,30))


class Tests(unittest.TestCase):
    def setUp(self):
        self.b=f.Binder()
        self.m=m=NS(last_target_coord=np.array([2.,1.]),clouds={})
        m.has_object=lambda k:bool(len(m.clouds.get(k,())))
        self.p=p=NS(_object_map=m,_target_object='item',_obstacle_map=NS(),
            _cur_floor_index=0,_observations_cache={'robot_height':0.,'robot_xy':[0.,0.]},
            fist_detect=False,double_detect=False,_last_object_goal=np.array([1.,0.]),
            _last_goal=np.array([3.,4.]),_pointnav_policy=Mock(),min_distance_xy=.55,
            invalied_navigation_goal=[(3,1)],navigation_steps=12,_try_to_navigate_step=18,
            _binding_receipt={'live_ids':[1]},_reconcile_records=[('key','yes')])
        self.cloud=np.c_[np.linspace(1,4,40),np.ones(40),np.full(40,.45),np.ones(40)]
        m.clouds={'item':self.cloud.copy(),'fixture':self.cloud.copy()}
        self.b.check(p,'before_write')
        self.b.parts=[f.Batch(1,self.cloud.copy(),0.)]
        self.b.sync(p)
        self.b.anchors=[f.conflict.binding.Anchor(1,1,self.cloud[:,:3].copy())]

    def test_switch_between_update_and_act(self):
        p=self.p
        p._obstacle_map=NS()
        self.b.check(p,'after_geometry')
        self.assertFalse(self.m.has_object('item'))
        self.assertTrue(self.m.has_object('fixture'))
        self.assertIsNone(p._binding_receipt)
        self.assertFalse(p._reconcile_records)
        self.assertFalse(self.b.anchors)
        self.assertFalse(p.invalied_navigation_goal)
        self.assertTrue(p.fist_detect and p.double_detect)
        self.assertIsNone(self.m.last_target_coord)
        self.assertIsNone(p._last_object_goal)
        self.assertTrue(np.isinf(p.min_distance_xy))
        self.assertEqual((p.navigation_steps,p._try_to_navigate_step),(0,0))
        p._pointnav_policy.reset.assert_called_once()

    def test_index_shift_is_not_a_floor_change(self):
        self.p._cur_floor_index+=1
        self.b.check(self.p,'after_geometry')
        self.assertTrue(self.m.has_object('item'))
        self.assertFalse(self.b.changes)

    def test_switch_before_detector_then_reacquire(self):
        old=self.p._obstacle_map
        self.p._obstacle_map=NS()
        self.b.begin(self.p)
        self.assertFalse(self.m.has_object('item'))
        self.assertTrue(self.b.ask(self.p,0,None))
        self.b.yes(self.p)
        self.p._num_steps=5
        self.m.update_map=lambda name,*args:self.m.clouds.update({name:self.cloud.copy()})
        self.b.write(self.p,'item',None,np.pad(np.ones((6,6),bool),2))
        self.b.end(self.p)
        self.assertEqual(self.b.logs[-1]['result'],'committed')
        self.assertTrue(self.m.has_object('item'))
        self.p._obstacle_map=old
        self.b.check(self.p,'after_geometry')
        self.assertEqual(self.p.invalied_navigation_goal,[(3,1)])
        self.assertFalse(self.m.has_object('item'))

    def test_height_veto_before_map_change(self):
        self.p._observations_cache['robot_height']=1.3
        self.b.begin(self.p)
        self.assertFalse(self.m.has_object('item'))
        self.assertTrue(self.p.fist_detect)
        self.assertEqual(self.b.changes[0]['reason'],'surface_below_floor')

    def test_mixed_batches_and_coincident_samples(self):
        other=self.cloud.copy()
        other[1:,0]+=7.
        self.m.clouds['item']=np.vstack([self.cloud,other])
        self.b.parts.append(f.Batch(2,other,1.3))
        self.p._observations_cache['robot_height']=1.3
        self.b.check(self.p,'before_write')
        np.testing.assert_allclose(self.m.clouds['item'][-len(other):],other)
        self.assertEqual(len(self.m.clouds['item']),len(other)+1)
        self.assertIsNone(self.m.last_target_coord)

    def test_small_ramp_and_partial_surface(self):
        self.p._observations_cache['robot_height']=.5
        self.b.check(self.p,'before_write')
        self.assertFalse(self.b.changes)
        self.b.parts[0].xyz[1,2]=.95
        self.p._observations_cache['robot_height']=.91
        self.b.check(self.p,'before_write')
        self.assertFalse(self.b.changes)

    def test_reset_does_not_revive_archived_cloud(self):
        self.m.clouds={}
        self.b.begin(self.p)
        self.assertFalse(self.b.parts)
        self.assertFalse(self.b.anchors)
        self.assertFalse(self.m.has_object('item'))
