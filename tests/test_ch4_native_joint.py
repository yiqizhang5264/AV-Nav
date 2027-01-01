import sys
import unittest
from importlib.util import find_spec
from types import SimpleNamespace as NS
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_native_joint as native
from ch4_native_audit import native_stop


class NativeJoint(unittest.TestCase):
    def setUp(self):
        from ch4_live_signal import F
        self.f = F
        self.h = self.view(0.)
        self.c = self.view(.3)
        self.track = 'track'
        self.floor = NS(_look_for_downstair_flag=False)
        self.a = native.ev.TriggerView(self.track, id(self.floor), 1, 0, self.h)
        self.points = native.rec.points(self.h)
        self.write = dict(id=3, asked=True, result='committed', appended=900, cells=260)
        self.row = dict(t=4, vote='yes', idx=0, view=self.c)

    def view(self, y):
        mask = np.zeros((480,640), bool)
        dx = int(round(y*self.f/2))
        mask[185:292, 235-dx:401-dx] = True
        return dict(f=self.f, pose=np.array([0., y, .88]),
                    axes=np.array([[0,0,1],[1,0,0],[0,-1,0.]]),
                    mask=mask, depth=np.full((480,640), 2.))

    def test_binding(self):
        r = dict(queries=[self.write], live_ids=[3])
        self.assertIsNotNone(native.committed(r, [self.row], 4))
        for t, rows in [(3,[self.row]),(4,[self.row]*2),(4,[])]:
            self.assertIsNone(native.committed(r, rows, t))
        for patch in [dict(live_ids=[]), dict(live_ids=[1,3]),
                      dict(queries=[dict(self.write, result='reused')])]:
            self.assertIsNone(native.committed(dict(r,**patch), [self.row],4))

    def test_duplicate_and_disagreement(self):
        shared, _ = native.paired_surface(self.a, self.h, self.points)
        self.assertIsNone(shared)
        shared, _ = native.paired_surface(self.a, dict(self.c,depth=self.c['depth']+.4), self.points)
        self.assertIsNone(shared)
        shared, _ = native.paired_surface(self.a, self.c, self.points + 1.)
        self.assertIsNone(shared)

    def controller(self):
        if find_spec('cv2') is None:
            self.skipTest('native mask binding requires OpenCV')
        c = object.__new__(native.Controller)
        pts = native.rec.points(self.c)
        m = NS(has_object=lambda _:True, clouds={'c':np.column_stack([pts,np.ones(len(pts))])},
               get_best_object=lambda *args:pts[len(pts)//2,:2])
        c.policy = NS(_object_map=m,_target_object='c',_camera_height=.88,
                      _climb_stair_over=True,_done_initializing=True,_obstacle_map=self.floor,
                      _last_object_goal=None,invalied_navigation_goal=[],mode='explore')
        c.t, c.floor, c.xy = 4,self.floor,self.c['pose'][:2]
        c._pending_reconciliation, c._tracker_index = None,0
        c.boxes = [dict(mask=self.c['mask'])]
        c.rgb = np.zeros((480,640,3),np.uint8)
        self.write['mask_digest'] = native.rec.digest(native.rec.outline(c.rgb,self.c['mask']))
        c._write, c._prior = (self.write, self.row), self.points
        c._past, c._approach_trace = [self.a], ('live',)
        c.negative, c.track, c.round, c.f = [], self.track, 1, self.f
        c.trigger_geometry, c.points = self.a, self.points.copy()
        c.receipts = []
        c.log = lambda name,**kw:c.receipts.append((name,kw))
        return c

    def test_trigger_and_passive(self):
        for standalone in (True,False):
            c = self.controller()
            self.assertTrue(c._take(standalone),c.receipts)
            self.assertTrue(c.authorized)
            self.assertEqual(c.accepted,(c.track,c.plan_doc.key,c.round))
            self.assertGreaterEqual(len(c.shared),24)
            self.assertFalse(np.shares_memory(c.shared, c.points))

    def test_lost_mask_or_wrong_tracker(self):
        c = self.controller()
        self.write['mask_digest'] = 'other'
        self.assertFalse(c._take(False))
        c = self.controller()
        c._tracker_index = 1
        self.assertFalse(c._take(False))

    def test_terminal_cannot_use_invalid_stand(self):
        c = self.controller()
        self.assertTrue(c._take(False))
        key = c.bridge.key
        stop = dict(t=5,plan_key=key,track=c.track)
        events = dict(native_joint_certificate=[dict(t=4,**c.receipts[-1][1])],
                      native_joint_live=[dict(key=key,t=i) for i in (4,5)],
                      native_bound=[dict(t=4,votes={'0':'yes'})],
                      native_binding=[dict(t=4,live_ids=[3],queries=[self.write])],
                      stand_check=[dict(t=5,legacy=dict(valid=True),shared=dict(valid=True))],
                      override=[dict(t=5,action=0,phase='dock')])
        self.assertEqual(native_stop([stop],events.get,6,self.assertTrue),'verified_native_joint_dock')
        events['stand_check'][0]['shared']['valid'] = False
        with self.assertRaises(AssertionError):
            native_stop([stop],events.get,6,self.assertTrue)
