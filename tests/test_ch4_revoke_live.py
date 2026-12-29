from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_revoke_live as rev


def view(shift=0., x=0):
    m = np.zeros((480,640),bool)
    # The same plane in front of two cameras at a 30 cm baseline.
    u = 240-int(round(shift*160))+x
    m[140:310,u:u+160] = True
    return dict(f=320., mask=m, pose=np.array([shift,0.,.78]), axes=np.eye(3),
                depth=np.full((480,640),2.))


class TestRevoke(unittest.TestCase):
    def setUp(self):
        self.v = view()
        self.rec = rev.Rejected.from_views('x',6,[self.v],.88)
        self.one = self.rec.tree.data
        self.two = self.one+[1.5,0.,0.]
        self.other = self.one+[0.,2.,0.]
        self.xyz = np.vstack([self.one,self.two,self.other])
        self.cloud = np.column_stack([self.xyz,np.ones(len(self.xyz))])
        self.row = dict(t=8,vote='yes',view=view(.3))
        self.m = SimpleNamespace(clouds={'target':self.cloud}, last_target_coord=self.one[0,:2])
        self.m.has_object=lambda name:len(self.m.clouds[name])>0
        self.c = c = rev.Controller.__new__(rev.Controller)
        c.policy = SimpleNamespace(_object_map=self.m,_target_object='target',_camera_height=.88,
                                   _cur_floor_index=2,min_distance_xy=.5,navigation_steps=4)
        c.floor,c.t,c.log,c.target = object(),8,Mock(),'target'
        c.object_memory = SimpleNamespace(rejected={('target','x'):6})
        c.bank = []
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        c.dst = Path(temp.name)

    def test_native_height(self):
        np.testing.assert_allclose(self.one[:,2],2.88)
        np.testing.assert_allclose(self.rec.samples[:,2],2.78)

    def test_same_xy_other_z_is_not_lost(self):
        keep,negative,_ = rev.filter_cloud(self.one+[0.,0.,.5],[self.rec])
        self.assertTrue(keep.all())
        self.assertFalse(negative.any())

    def test_disjoint_history(self):
        keep,negative,used = rev.filter_cloud(self.cloud,[self.rec])
        self.assertEqual(negative.sum(),len(self.one))
        self.assertEqual(keep.sum(),len(self.two)+len(self.other))
        self.assertFalse(used)

    def test_mixed_rebind_ignores_opposed_yes(self):
        keep,negative,used = rev.filter_cloud(self.cloud,[self.rec],[(2,self.one),(3,self.two)])
        self.assertEqual(used,[3])
        np.testing.assert_array_equal(self.cloud[keep,:3],self.two)
        np.testing.assert_array_equal(self.cloud[negative,:3],self.one)

    def test_guard_on_future_write_and_empty(self):
        self.c.ledger().append(self.rec)
        self.c.screen(True)
        self.assertIsNone(self.m.last_target_coord)
        self.assertTrue(np.isinf(self.c.policy.min_distance_xy))
        self.m.clouds['target']=self.cloud[:len(self.one)]
        self.c.screen()
        self.assertFalse(self.m.has_object('target'))
        self.assertTrue(self.c.policy.fist_detect)

    def test_unrelated_goal_progress_preserved(self):
        self.c.ledger().append(self.rec)
        self.m.last_target_coord=self.two[0,:2]
        self.c.screen()
        self.assertEqual(self.c.policy.min_distance_xy,.5)
        self.assertEqual(self.c.policy.navigation_steps,4)

    def test_no_ban_across_floors_or_names(self):
        self.c.ledger().append(self.rec)
        self.c.policy._target_object='other'
        self.assertFalse(self.c.ledger())
        self.c.policy._target_object='target'
        self.c.floor=object()
        self.assertFalse(self.c.ledger())

    def test_correct_only_with_fresh_yes(self):
        self.assertIs(rev.recoverable([self.rec],[self.row],8),self.rec)
        for r in (dict(self.row,t=5),dict(self.row,vote='no'),dict(self.row,view=view(.01)),
                  dict(self.row,view=view(.3,205))):
            self.assertIsNone(rev.recoverable([self.rec],[r],8))
        self.assertIsNone(rev.recoverable([self.rec,self.rec],[self.row],8))
        self.assertIsNone(rev.recoverable([self.rec],[self.row,dict(self.row,vote='no')],8))

    def test_reinstate_does_not_resurrect_old_cloud(self):
        self.c.ledger().append(self.rec)
        self.c.screen(True)
        self.c.bank=[self.row]
        with patch.object(rev.multi.Controller,'decide',return_value=None):
            self.c.decide()
        self.assertFalse(self.c.ledger())
        self.assertFalse(self.c.object_memory.rejected)
        self.assertEqual(len(self.m.clouds['target']),2*len(self.one))

    def test_final_verdict_only(self):
        c=self.c
        c.verification_t=8
        c.exposures=[dict(t=8)]
        c.captures={8:('sha',self.v)}
        c.track='x'
        with patch.object(rev.multi.Controller,'finish', return_value=None):
            for reason in ('observed_no_target','semantic_unknown','association_conflict'):
                c.finish(reason)
                self.assertFalse(c.ledger())
            c.finish('semantic_negative')
        self.assertEqual(len(c.ledger()),1)
        self.assertTrue((c.dst/'eligibility_8.npz').exists())


if __name__=='__main__':
    unittest.main()
