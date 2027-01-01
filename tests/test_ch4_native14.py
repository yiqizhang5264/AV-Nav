import sys
from pathlib import Path
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_native14_metrics as m


class NativePairs(unittest.TestCase):
    def test_empty(self):
        v=m.summarize([])['all']
        self.assertEqual(v['n'],0)
        self.assertIsNone(v['mean_saved'])
        self.assertIsNone(v['spl_pp'])

    @staticmethod
    def pair(uid,i,j,saved):
        return dict(uid=uid,old=i,new=j,saved=saved,saved_m=.25*saved,spl_old=i*.6,
                    spl_new=j*.7,spl_pp=70*j-60*i, group='success' if i else 'miss',
                    first_entry=0,controlled=True,aligned_dock_fork=True,joint_stop=True)

    def test_flips_and_paths(self):
        rows=[self.pair('a',0,1,120),self.pair('b',1,0,90),self.pair('c',1,1,-9)]
        s=m.summarize(rows)
        self.assertEqual(s['all']['net'],0)
        self.assertEqual(s['miss']['gains'],['a'])
        self.assertEqual(s['success']['losses'],['b'])
        self.assertEqual(s['both_success']['mean_saved'],-9)
        self.assertEqual(s['all']['mean_saved'],67)
        self.assertEqual(s['all']['failed_joint_stops'],['b'])
        self.assertEqual(s['all']['spl_pp'],20/3)

    def test_fork_needs_same_observation_and_vote(self):
        info=dict(uid='e',pose=[0],success=1,steps=2,spl=.5,travel_m=.3,group='miss',
                  overrides=[1],native_dock_stop=True,source='verified_native_joint_dock',stop_t=1,entries=[1],deferred={})
        x,y=dict(info,path='a'),dict(info,path='b')
        events=[dict(t=1,event='native_bound',votes={'0':'yes'}),
                dict(t=1,event='native_binding',queries=[dict(result='committed',mask_digest='ok')])]
        new=events+[dict(t=1,event='native_joint_certificate',idx=0,digest='ok')]
        def aligned(start,changed):
            a=[dict(t=0,action=1,pre='same'),dict(t=1,pre='a',action=2)]
            b=[a[0],dict(t=1,pre=start,action=0)]
            with patch.object(m.audit,'lines',side_effect=[a,b,changed,new]):
                return m.paired(x,y,'C')['aligned_dock_fork']
        self.assertTrue(aligned('a',events))
        self.assertFalse(aligned('x',events))
        self.assertFalse(aligned('a',events[:1]))

    def test_different_pose_forbidden(self):
        with self.assertRaises(ValueError):
            m.paired(dict(uid='a',pose=[1]),dict(uid='a',pose=[2]),'H')
