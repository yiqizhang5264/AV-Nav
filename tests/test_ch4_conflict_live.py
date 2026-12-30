from types import SimpleNamespace as Obj
from pathlib import Path
from unittest.mock import patch,Mock
from collections import deque
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_conflict_live as live
from test_ch4_binding_live import Map,samples


def negative(t=2,track='candidate',offset=0.):
    xyz=samples(offset)[:,:3]
    return live.revoke.Rejected(track,t,xyz,np.array([[0.,0.,.88]]),live.cKDTree(xyz))


class ConflictTest(unittest.TestCase):
    def setUp(self):
        self.m=Map()
        self.m.last_target_coord=None
        self.p=Obj(fist_detect=True,_object_map=self.m,_target_object='object',
                   _num_steps=4,_obstacle_map=object(),_camera_height=.88,
                   _observations_cache={'robot_xy':np.array([.5,0])})
        self.state=live.book(self.p)
        self.b=live.Binder()
        self.c=object.__new__(live.Controller)
        self.c.policy=self.p
        self.c.bank=deque(maxlen=24)
        self.c.log=Mock()
        self.c.track='candidate'
        self.c.round=1
        self.c.t=2
        self.c.captures={2:('x',{})}

    def yes(self,offset=0.,cut=False):
        b,p=self.b,self.p
        b.begin(p)
        self.assertTrue(b.ask(p,0,None,True))
        p._reconcile_records=[('mask','yes')]
        b.yes(p)
        self.m.new=samples(offset)
        mask=np.zeros((20,20),np.uint8)
        mask[4:10,(0 if cut else 2):15]=1
        b.write(p,'object',None,mask)
        b.end(p)
        return b.logs[-1]['result']

    def test_conflict_intercepts_before_native(self):
        self.state.add(negative())
        self.assertEqual(self.yes(cut=True),'disputed')
        self.assertTrue(self.p.fist_detect)
        self.assertFalse(self.m.has_object('object'))
        self.assertFalse(self.p._reconcile_records)
        self.assertFalse(self.b.anchors)
        self.assertIsNone(self.state.pending['candidate'].witness)

    def test_independent_correction_only(self):
        self.state.add(negative())
        self.assertEqual(self.yes(),'disputed')
        self.p._num_steps+=1
        self.assertEqual(self.yes(),'disputed')
        self.p._observations_cache['robot_xy']=np.array([1.,0])
        self.assertEqual(self.yes(cut=True),'disputed')
        self.p._num_steps+=1
        self.assertEqual(self.yes(),'committed')
        self.assertFalse(self.state.pending)
        self.assertEqual(len(self.m.clouds['object']),49)

    def test_new_opposition_voids_witness(self):
        self.state.add(negative())
        self.yes()
        self.state.add(negative(6))
        self.p._num_steps=7
        self.p._observations_cache['robot_xy']=np.array([1.,0])
        self.assertEqual(self.yes(),'disputed')

    def test_other_instance_floor_and_class(self):
        self.state.add(negative())
        self.assertEqual(self.yes(.8),'committed')
        self.assertEqual(self.yes(),'disputed')
        np.testing.assert_array_equal(self.m.clouds['object'],samples(.8))
        self.p._target_object='another'
        self.assertFalse(live.book(self.p).pending)
        self.p._target_object='object'
        self.p._obstacle_map=object()
        self.assertFalse(live.book(self.p).pending)

    def test_ambiguous_not_correction(self):
        self.state.add(negative())
        self.state.add(negative(track='other'))
        self.assertEqual(self.yes(),'disputed')
        self.assertTrue(all(r.witness is None for r in self.state.pending.values()))

    def test_before_negative_and_cached_goal(self):
        self.yes()
        self.c.bank.extend([dict(vote='yes',t=4),dict(vote='no',t=2)])
        self.m.last_target_coord=samples()[0,:2]
        self.p._num_steps=5
        self.yes(.8)
        self.state.add(negative(6))
        self.c.rescreen()
        self.assertIsNone(self.m.last_target_coord)
        self.assertEqual(self.c.bank[0]['vote'],'no')
        np.testing.assert_array_equal(self.m.clouds['object'],samples(.8))
        self.assertIsNone(self.state.screen(self.p))

    def test_late_restore(self):
        self.state.add(negative())
        self.m.clouds['object']=np.vstack([samples(),samples(.8)])
        self.c.rescreen()
        np.testing.assert_array_equal(self.m.clouds['object'],samples(.8))
        self.m.clouds['object']=samples()
        self.c.rescreen()
        self.assertFalse(self.m.has_object('object'))

    def test_only_verified_prefix_can_open_dispute(self):
        with patch.object(live.binding.Controller,'assess') as mock, patch.object(
                live.revoke.Rejected,'from_views',return_value=negative()):
            for reason in ('semantic_unknown','unlinked_history','observed_no_target'):
                mock.return_value=reason
                self.c.assess([dict(t=2)],prefix_order=('A','B'))
                self.assertFalse(self.state.pending)
            mock.return_value='semantic_negative'
            self.c.assess([dict(t=2)],prefix_order=('A','B'))
            self.assertIn('candidate',self.state.pending)
            mock.return_value=None
            self.c.assess([dict(t=2)])
            self.assertFalse(self.state.pending)

    def test_real_view_height(self):
        mask=np.zeros((480,640),bool)
        mask[120:320,220:360]=True
        v=dict(mask=mask,axes=np.eye(3),pose=np.array([0.,0.,1.08]),
               f=320.,depth=np.ones_like(mask,float)*2.)
        rec=live.revoke.Rejected.from_views('candidate',1,[v],.88)
        self.assertTrue(np.allclose(rec.tree.data[:,2],2.88))
        self.state.add(rec)
        self.assertTrue(self.state.matches(rec.tree.data))
        self.assertFalse(self.state.matches(rec.samples))
