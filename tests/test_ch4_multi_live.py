from pathlib import Path
import sys
import unittest
from unittest.mock import patch, Mock

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import ch4_multi_live as live
from ch4_evidence import observation, spatial


def box(left, right, score=.5):
    m = np.zeros((480, 640), dtype=bool)
    m[120:310, left:right] = True
    return dict(mask=m, box=[left,120,right,310], score=score)


class TestMultiAssociation(unittest.TestCase):
    def setUp(self):
        self.frame = (np.zeros(3), np.eye(3), np.full((480,640), 2., float))
        self.goal, self.other = box(230,390,.32), box(420,555,.95)
        self.history = spatial.photo_cloud(observation(self.frame,self.goal,320.))[0][::3]
        c = self.c = live.Controller.__new__(live.Controller)
        c.t,c.track,c.begin,c.floor,c.round=30,'instance',4,object(),2
        c.rgb=np.zeros((480,640,3),np.uint8)
        c.captures={}
        c.f,c.frames,c.phase=320.,[self.frame],'trip'
        c.mode='stable_route'
        c.log=Mock()
        c.boxes=[self.other,self.goal]
        c._tracker_index=1
        c._history=(c.track,c.begin,id(c.floor),c.t,self.history)

    def check(self, valid=True):
        return self.c.check_framing(dict(valid=valid),dict(bbox=[228,119,395,310]))

    def test_correct_mask_index_and_immutable_input(self):
        orig=self.c.boxes
        self.assertEqual(self.check()['bound_index'],1)
        self.assertIs(orig,self.c.boxes)
        image,view=self.c.captures[30]
        np.testing.assert_array_equal(view['raw_mask'],self.goal['mask'])
        np.testing.assert_array_equal(view['mask'],self.goal['mask'])
        self.assertEqual(image,live.evidence.policy.sha(self.c.rgb.tobytes()))

    def test_order_invariant(self):
        self.c.boxes.reverse()
        self.c._tracker_index=0
        self.assertEqual(self.check()['bound_index'],0)

    def test_duplicate_or_partial_competitor(self):
        for other in [self.goal,box(348,520)]:
            self.c.boxes=[other,self.goal]
            self.assertFalse(self.check()['valid'])
            self.assertFalse(self.c.captures)

    def test_tracker_disagrees(self):
        for i in [None,0]:
            self.c._tracker_index=i
            self.assertFalse(self.check()['valid'])

    def test_invalid_or_occluded_reference(self):
        self.frame[2][:]=1.
        self.assertFalse(self.check()['valid'])
        self.frame[2][:]=np.nan
        self.assertFalse(self.check()['valid'])

    def test_no_self_matching(self):
        self.c._history=None
        self.assertFalse(self.check()['valid'])
        self.c._history=('wrong',4,id(self.c.floor),30,self.history)
        self.assertFalse(self.check()['valid'])

    def test_unaffected_paths(self):
        self.assertFalse(self.check(False)['valid'])
        self.c.boxes=[]
        self.assertEqual(self.check()['reason'],'no_unique_live_mask')
        self.c.boxes=[self.goal]
        self.assertTrue(self.check()['valid'])
        self.c.log.assert_not_called()

    def test_cut_mask_still_rejected(self):
        self.goal['mask'][0,320]=True
        self.assertFalse(self.check()['valid'])
        self.assertFalse(self.c.captures)

    def test_measured_preupdate_reference(self):
        c=self.c
        c.points=self.history.copy()
        def update(cc):
            cc.points[:]=0
            cc._tracker_index=1
            return self.check()
        with patch.object(live.naming.Controller,'decide',update):
            self.assertTrue(c.decide()['valid'])
        self.assertIsNone(c._history)
