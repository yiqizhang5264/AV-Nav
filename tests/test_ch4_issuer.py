"""CPU tests of native authorization and geometry in the same online hooks."""
from collections import deque
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_floorproof as f


class TestIssuer(unittest.TestCase):
    def setUp(self):
        self.b=f.Binder()
        self.m=m=NS(last_target_coord=None,clouds={})
        m.has_object=lambda name: bool(len(m.clouds.get(name,())))
        self.p=NS(_object_map=m,_target_object='chair',_obstacle_map=NS(),
                  _observations_cache={'robot_height':0.,'robot_xy':[0.,0.]},
                  fist_detect=True,double_detect=True,_last_object_goal=None,
                  _pointnav_policy=Mock(),invalied_navigation_goal=[],
                  _binding_receipt=None,_reconcile_records=[])
        self.xy=np.c_[np.linspace(1,4,40),np.ones(40)]
        self.anchor=self.cloud(.45)
        self.child=self.cloud(.50)

    def cloud(self,height,dx=0.):
        return np.c_[self.xy+[dx,0],np.full(40,height),np.ones(40)]

    def frame(self,t,*batches):
        p,m,b=self.p,self.m,self.b
        p._num_steps=t
        p._reconcile_records=[]
        b.begin(p)
        for idx,(rows,affirm) in enumerate(batches):
            m.update_map=lambda name,*args: m.clouds.update({
                name: np.vstack((m.clouds.get(name,np.empty((0,4))),rows))})
            ask=b.ask(p,idx,rows[:,:3],force=affirm)
            self.assertEqual(ask,affirm)
            if ask:
                p._reconcile_records.append((f'{t}/{idx}','yes'))
                b.yes(p)
            b.write(p,'chair',None,np.pad(np.ones((6,6),bool),2))
            self.assertEqual(b.current['result'],'committed' if affirm else 'reused')
        b.end(p)

    def setup_pair(self):
        self.frame(1,(self.anchor,True))
        self.frame(2,(self.child,False))
        self.assertEqual(self.b.parts[-1].reuse_id,1)
        self.m.last_target_coord=self.p._last_object_goal=self.xy[0].copy()

    def test_height_retires_unconfirmed_descendants_and_goal(self):
        self.setup_pair()
        self.frame(3,(self.cloud(.51),False))
        self.p._observations_cache['robot_height']=.55
        self.frame(4)
        self.assertFalse(self.m.has_object('chair'))
        self.assertTrue(self.p.fist_detect)
        self.assertIsNone(self.m.last_target_coord)
        self.assertIsNone(self.p._last_object_goal)
        self.assertEqual(self.p._binding_receipt['live_ids'],[])
        self.assertEqual(self.b.changes[-1]['expired_reuses'],[(2,0,1),(3,0,1)])
        self.assertFalse(self.b.parts)
        self.p._pointnav_policy.reset.assert_called_once()

    def test_same_location_can_be_reconfirmed_in_same_step(self):
        self.setup_pair()
        self.p._observations_cache['robot_height']=.55
        self.frame(3,(self.child,True))
        self.assertEqual(self.p._binding_receipt['live_ids'],[2])
        np.testing.assert_array_equal(self.m.clouds['chair'],self.child)
        self.frame(4,(self.child,False))
        self.assertEqual(self.b.parts[-1].reuse_id,2)

    def test_native_filter_removes_last_issuer_support(self):
        self.setup_pair()
        self.m.clouds['chair']=self.m.clouds['chair'][20:].copy()
        self.b.check(self.p,'after_geometry')
        self.assertFalse(self.m.has_object('chair'))
        self.assertEqual(self.b.changes[-1]['reason'],'issuer_expired')
        self.assertEqual(self.b.changes[-1]['lost_issuers'],[1])
        self.assertIsNone(self.p._binding_receipt)

    def test_other_confirmed_surface_and_history_survive(self):
        other=self.cloud(.75,dx=10.)
        self.frame(1,(self.anchor,True),(other,True))
        self.frame(2,(self.child,False),(self.cloud(.77,dx=10.),False))
        self.p._observations_cache['robot_height']=.55
        self.frame(3)
        self.assertEqual(self.p._binding_receipt['live_ids'],[2])
        self.assertEqual(self.b.changes[-1]['expired_observations'],[(1,0),(2,0)])
        self.assertEqual(len(self.m.clouds['chair']),80)
        self.assertTrue((self.m.clouds['chair'][:,0]>10.).all())
        obj=NS(bridge_binder=self.b,bank=deque([{'t':1,'idx':i} for i in (0,1)],maxlen=24),
               _past=deque([NS(t=2,index=0),NS(t=5,index=0)],maxlen=12))
        f.Controller._drain(obj,self.p)
        self.assertEqual(list(obj.bank),[{'t':1,'idx':1}])
        self.assertEqual([v.t for v in obj._past],[5])

    def test_old_id_cannot_borrow_coincident_fresh_evidence(self):
        self.setup_pair()
        self.p._observations_cache['robot_height']=.20
        self.frame(3,(self.anchor,True))
        self.p._observations_cache['robot_height']=.55
        self.frame(4)
        self.assertEqual(self.p._binding_receipt['live_ids'],[2])
        self.assertEqual(len(self.b.parts),1)
        self.assertEqual(self.b.parts[0].issued_id,2)
        np.testing.assert_array_equal(self.m.clouds['chair'],self.anchor)

    def test_issuer_removed_between_write_and_control(self):
        self.setup_pair()
        self.b.anchors.clear()
        self.b.check(self.p,'after_geometry')
        self.assertFalse(self.m.has_object('chair'))
        self.assertIsNone(self.p._binding_receipt)
        self.assertEqual(self.b.changes[-1]['lost_issuers'],[1])

    def test_filtered_independent_cloud_survives_reuse_expiry(self):
        other=self.cloud(.75,dx=10.)
        self.setup_pair()
        self.frame(3,(other,True))
        self.m.clouds['chair']=np.vstack([self.child,other[2:]])
        self.b.check(self.p,'after_handback')
        self.assertEqual(self.p._binding_receipt['live_ids'],[2])
        np.testing.assert_array_equal(self.m.clouds['chair'],other[2:])

    def test_reused_batch_expiring_does_not_revoke_issuer(self):
        self.frame(1,(self.child,True))
        self.frame(2,(self.anchor,False))
        self.p._observations_cache['robot_height']=.55
        self.frame(3)
        self.assertEqual(self.p._binding_receipt['live_ids'],[1])
        np.testing.assert_array_equal(self.m.clouds['chair'],self.child)

    def test_unchanged_receipt_keeps_all_evidence(self):
        self.setup_pair()
        self.frame(3)
        self.assertFalse(self.b.changes)
        self.assertEqual(self.p._binding_receipt['live_ids'],[1])
        self.assertEqual(len(self.m.clouds['chair']),80)
        self.p._pointnav_policy.reset.assert_not_called()


if __name__=='__main__':
    unittest.main()
