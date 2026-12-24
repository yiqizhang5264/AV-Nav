from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from ch4_object_memory import ObjectMemory
import ch4_live_signal as signal
import ch4_evidence as evidence


class MemoryTest(unittest.TestCase):
    def setUp(self):
        self.mem = ObjectMemory()
        self.pose = np.array([0., 0., .88])
        self.axes = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
        self.depth = np.full((480, 640), 2.)
        self.mask = np.zeros_like(self.depth, dtype=bool)
        self.mask[200:290, :120] = True
        self.b = dict(box=[0,200,120,290], score=.9, mask=self.mask)
        self.frame = self.pose, self.axes, self.depth
        self.view = evidence.observation(self.frame, self.b, signal.F)
        self.points = signal._points(self.frame, self.mask)

    def save(self, track='one', rounds=1, z=1.5):
        trigger = SimpleNamespace(view=self.view, track=track)
        budget = SimpleNamespace(track=track, rounds=rounds, boxes={(5,0)},
                                 xy=np.array([1.,0.]), t=10)
        return self.mem.archive('bed', budget, trigger, z)

    def match(self, origin=1.5, target='bed', t=100):
        return self.mem.lookup(target,self.frame,self.mask,self.points,origin,signal.F,t)

    def test_initial_observation_across_map_heights(self):
        self.mem.reject('one', 8, 'bed')
        self.save()
        self.pose[2] += .3
        self.assertEqual(self.match(1.2)['blocked'], 'object_review_rejected')
        self.assertIsNone(self.match(4.2)['track'])
        self.assertIsNone(self.match(1.2, target='chair')['track'])
        self.assertFalse(ObjectMemory().rejected)

    def test_not_a_radius_blacklist_and_no_ambiguous_rejection(self):
        self.save()
        self.mem.reject('one', 10, 'bed')
        self.depth[:] = 2.25
        self.assertIsNone(self.match()['track'])
        self.depth[:] = 2.
        self.save('two')
        info = self.match()
        self.assertIsNone(info['blocked'])
        self.assertEqual(info['status'], 'ambiguous')
        self.assertEqual(self.mem.resolve('bed',dict(object_match=info),None,None,
                                          self.pose[:2],100),(None,'ambiguous_history'))

    def test_budget_follows_measured_surface_even_when_local_ledger_empty(self):
        self.save(rounds=2)
        self.assertEqual(self.match(t=12)['blocked'], 'no_new_baseline')
        result = self.match()
        self.assertIsNone(result['blocked'])
        obj, why = self.mem.resolve('bed',dict(object_match=result),None,None,
                                    self.pose[:2],100)
        self.assertIsNone(why)
        self.assertEqual((obj.track,obj.rounds),('one',2))
        self.save(rounds=3)
        self.assertEqual(self.match()['blocked'], 'object_round_limit')

    def test_filtered_before_size_or_turn_but_other_instances_can_request(self):
        with tempfile.TemporaryDirectory() as root:
            model = signal.LiveSignal('bed',0,root)
            model.object_memory = self.mem
            model.origin_z = 1.5
            self.save()
            self.mem.reject('one',10,'bed')
            rgb = np.zeros((480,640,3),dtype=np.uint8)
            right = dict(self.b, box=[520,200,640,290], mask=self.mask[:,::-1])
            with patch.object(model,'_size',side_effect=RuntimeError('test')) as spy:
                _,_,info = model.propose([self.frame],rgb,[self.b],100)
                self.assertEqual(info['candidates'][0]['reason'],'object_review_rejected')
                self.assertNotIn('action',info)
                spy.assert_not_called()
                _,_,both = model.propose([self.frame],rgb,[self.b,right],101)
                self.assertEqual(both['candidates'][1]['reason'],'prior_failed')
                self.assertEqual(spy.call_count,1)
            self.assertTrue(np.array_equal(self.b['mask'],self.mask))
