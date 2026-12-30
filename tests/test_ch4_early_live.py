from pathlib import Path
from types import SimpleNamespace as Obj
import sys
import unittest
from unittest.mock import Mock
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_early_live as early


def packet(t,x,pitch=0.,track='id',shift=0.,digest=None):
    q=np.mgrid[-6:7,-6:7].reshape(2,-1).T*.05
    xyz=np.column_stack((q,np.zeros(len(q))))+[shift,0.,1.]
    poses=np.array([[x,0.,1.]])
    rec=early.conflict.revoke.Rejected(track,t,xyz,poses,early.conflict.cKDTree(xyz))
    photo=dict(t=t,rgb_sha256=digest or str(t),pose=[x,0.,0.,pitch],station='B')
    return early.observation(rec,[photo]),photo


class Criteria(unittest.TestCase):
    def setUp(self):
        self.a,_=packet(1,0.)

    def test_no_repeat_even_with_distinct_queries(self):
        for second in (packet(2,.75,digest='1')[0],packet(2,.12,45.)[0],
                       packet(2,.6,30.,track='other')[0]):
            self.assertFalse(early.evidence_pair(self.a,second)[0])
        b,_=packet(2,.75)
        b.steps=frozenset((1,2))
        self.assertFalse(early.evidence_pair(self.a,b)[0])

    def test_neighbour_and_same_physical_location(self):
        self.assertFalse(early.evidence_pair(self.a,packet(2,.6,30.,shift=.85)[0])[0])
        self.assertFalse(early.evidence_pair(self.a,packet(2,0.,45.)[0])[0])

    def test_translation_without_novelty(self):
        one,_=packet(1,-.2)
        two,_=packet(2,.2)
        ok,r=early.evidence_pair(one,two)
        self.assertFalse(ok)
        self.assertEqual(r['reason'],'redundant')

    def test_pose_or_range_or_new_surface(self):
        one,_=packet(1,-.2)
        for second in (packet(2,.2,30.)[0],packet(2,1.)[0],packet(2,.2,shift=.25)[0]):
            self.assertTrue(early.evidence_pair(one,second)[0])

    def test_consensus_is_reversible_and_scoped(self):
        s=early.conflict.Book()
        m=early.Memory()
        s.add(self.a.rec)
        h=m.record('bed','id',s)
        self.assertFalse(h.consider(self.a,False)[0])
        b,_=packet(2,.6,30.)
        s.add(b.rec)
        self.assertTrue(h.consider(b,False)[0])
        self.assertEqual(m.blocked('bed','id',[1.,1.],31),'negative_consensus')
        self.assertFalse(m.rejected)
        self.assertIsNone(m.blocked('bed','other',[1.,1.],31))
        self.assertIsNone(m.blocked('chair','id',[1.,1.],31))
        s.pending['id'].witness=(3,)
        self.assertIsNone(m.blocked('bed','id',[1.,1.],31))
        del s.pending['id']
        self.assertFalse(h.paused())

    def test_opposition_resets_evidence(self):
        s=early.conflict.Book()
        s.add(self.a.rec)
        h=early.Memory().record('bed','id',s)
        h.consider(self.a,False)
        self.assertFalse(h.consider(packet(2,.6,30.)[0],True)[0])
        self.assertFalse(h.samples)

    def test_surface_match_before_size_prompt(self):
        s=early.conflict.Book()
        m=early.Memory()
        s.add(self.a.rec)
        h=m.record('bed','id',s)
        h.consider(self.a,False)
        h.consider(packet(2,.6,30.)[0],False)
        depth=np.ones((480,640))
        mask=np.zeros_like(depth,bool)
        mask[150:330,230:410]=True
        pose=np.zeros(3)
        def lookup():
            return m.lookup('bed',(pose,np.eye(3),depth),mask,self.a.rec.samples,0.,320.,8)
        self.assertEqual(lookup()['blocked'],'negative_consensus')
        pose[0]=2.
        self.assertIsNone(lookup()['blocked'])


class Exit(unittest.TestCase):
    def setUp(self):
        c=self.ctrl=object.__new__(early.Controller)
        c.policy=Obj(_target_object='object',_obstacle_map=object())
        c.object_memory=early.Memory()
        c.track='id'
        c.target='object'
        c.round=1
        c.origin_z=0.
        c.station_order=('B','A')
        c.plan_doc=Obj(key='k')
        c.queue=['B','A']
        c.exposures=[]
        c.log=Mock()
        c.archive=Mock()
        c.phase='trip'
        c.pitch=-30
        c.store=early.conflict.book(c.policy)
        c.assess=Mock()
        c.reconsider_at_station=Mock(return_value=False)

    def test_exit_flattens_camera_without_formal_rejection(self):
        c=self.ctrl
        for t,x in ((1,0.),(2,.8)):
            item,photo=packet(t,x,-30.)
            c.t=t
            c.queue=['B','A']
            c.exposures=[]
            c.store.add(item.rec)
            c.assess.return_value='semantic_negative'
            act=c.accept_station(photo)
            self.assertEqual(act,4)
            self.assertEqual(c.phase,'trip' if t==1 else 'native')
            self.assertEqual(c.assess.call_count,t)
        self.assertFalse(c.queue)
        self.assertEqual(c.archive.call_count,1)
        self.assertFalse(c.object_memory.rejected)
        self.assertIn('id',c.store.pending)

    def test_unknown_cannot_suspend(self):
        c=self.ctrl
        c.assess.return_value='semantic_unknown'
        c.t=3
        c.accept_station(packet(3,.3)[1])
        self.assertEqual(c.queue,['A'])
        self.assertFalse(c.object_memory.histories)

    def test_early_positive_preserved(self):
        c=self.ctrl
        c.assess.return_value=None
        c.begin_dock=Mock(return_value=1)
        self.assertEqual(c.accept_station(packet(1,0.)[1]),1)
        self.assertEqual(c.assess.call_count,1)
        c.begin_dock.assert_called_once()
