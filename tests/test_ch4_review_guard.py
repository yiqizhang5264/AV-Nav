from pathlib import Path
import sys
import unittest
import numpy as np
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_review_guard as g
from ch4_object_memory import ObjectMemory


class ReviewGuardTest(unittest.TestCase):
    def setUp(self):
        self.q=dict(geometry_before_binding=True,in_frame=1.,supported=.9985,n=350,
                    legacy=dict(valid=True),valid=False,reason='no_unique_live_mask')
        self.pr=dict(bbox=[100,100,230,230])

    def test_no_stale_or_missing_evidence(self):
        a=np.zeros((12,10,3),dtype='uint8')
        for saved in [None,(1,a,[]),(2,a+1,[])]:
            self.assertIsNone(g.current_yolo(saved,2,a))
        self.assertEqual(g.current_yolo((2,a.copy(),[]),2,a),[])
        self.assertEqual(g.miss_reason(self.q,self.pr,None,[]),'unverified_detector')

    def test_exact_threshold_and_required_gates(self):
        self.assertEqual(g.miss_reason(self.q,self.pr,[],[]),'observed_no_target')
        for delta in (dict(supported=.998499),dict(supported=np.nan),dict(n=0),
                      dict(geometry_before_binding=False),dict(in_frame=.999),
                      dict(legacy=dict(valid=False))):
            self.assertNotEqual(g.miss_reason(dict(self.q,**delta),self.pr,[],[]),'observed_no_target')
        self.assertEqual(g.miss_reason(self.q,None,[],[]),'framing')

    def test_weak_box_and_conflicting_fallback(self):
        overlap=[dict(box=[125,95,170,195],score=.12)]
        far=[dict(box=[360,80,430,160],score=.97)]
        self.assertEqual(g.miss_reason(self.q,self.pr,overlap,overlap),'yolo_candidate')
        self.assertEqual(g.miss_reason(self.q,self.pr,[],overlap),'conflicting_candidate')
        self.assertEqual(g.miss_reason(self.q,self.pr,far,far),'observed_no_target')

    def test_no_mask_needed_no_native_veto(self):
        c=SimpleNamespace(log=Mock(),track='k',t=9,round=1,target='bed',
                          object_memory=ObjectMemory(),negative=[],boxes=[],yolo_boxes=[])
        self.assertTrue(g.Controller.reject_empty_station(c,self.q,self.pr))
        self.assertEqual(c.negative,[])
        self.assertEqual(c.object_memory.rejected,{('bed','k'):9})
        self.assertFalse(g.key.Controller.review_guard)
        self.assertTrue(g.Controller.review_guard)
