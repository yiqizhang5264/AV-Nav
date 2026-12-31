import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_p1 as p


def value(reason='miss',xy=(2.25,0.),n=2,left=50,cost=2,linked=False):
    history=[dict(t=i,xy=(2.,0.),goal=(2.,0.),reason=reason,margin=0.)for i in range(n)]
    return p.utility(history,xy,dict(edge=.1),np.array([0.,0.]),cost,left,8,linked)


class TestAdaptive(unittest.TestCase):
    def test_no_confirmation_from_missing_detector(self):
        check=dict(reason='no_unique_live_mask')
        self.assertEqual(p.classify(check,True,0,False),'unverified')
        self.assertEqual(p.classify(check,True,0,True),'miss')
        self.assertEqual(p.classify(check,True,2,False),'multi')
        self.assertEqual(p.classify(dict(measured_edge=True),True,1,False),'edge')

    def test_repeated_no_box_or_linked_evidence(self):
        self.assertLess(value()['net'],0)
        self.assertGreater(value(linked=True)['net'],0)
        self.assertGreater(value(xy=(1.,2.))['net'],0)
        self.assertGreater(value(n=1)['net'],0)

    def test_cost_and_ambiguity(self):
        self.assertLess(value('multi')['net'],0)
        self.assertGreater(value('multi',xy=(0.,2.))['net'],0)
        self.assertGreater(value('edge')['net'],0)
        self.assertLess(value('edge',left=9)['net'],0)
        self.assertLess(value('route_or_safety',xy=(2.,0.))['net'],0)
        self.assertLess(value('route_or_safety',cost=100)['net'],0)

    def controller(self):
        c=object.__new__(p.Controller)
        c.track='obj'; c.round=1; c.attempt=3;c._seen=0;c.queue=['B','C']
        c.exposures=[dict(station='A')]; c._parked={}
        c._trials={'B':[dict(reason='miss',t=i) for i in (1,2)]}
        c.log=lambda *a,**kw:None
        c.plan_doc=Obj(key='original',groups=('A','B','C'))
        c.t=9;c.phase='trip';c.xy=np.array([0.,0.]); c.pitch=c.yaw=0.
        c.policy=Obj(_pitch_angle_offset=30)
        c.available=96;c.begin=0;c.g=dict(center=np.array([2.,0.]))
        return c

    def test_reorder_preserves_photos_and_attempt(self):
        c=self.controller()
        c.score=lambda slot,*_:dict(net=1 if slot=='C' else -1)
        self.assertTrue(c.arbitrate())
        self.assertEqual((c.station_order,c.queue,c.attempt),(('A','C','B'),['C','B'],1))
        self.assertEqual(c.exposures,[dict(station='A')])
        self.assertEqual(c._parked,{'B':3})
        c.queue.pop(0)
        c.finish=lambda why:why
        self.assertEqual(c.advance(),'p1_deferred')
        self.assertEqual(c.attempt,3)
        self.assertFalse(c._parked)

    def test_actual_cost_and_score(self):
        c=self.controller()
        c.exposures=[]
        c.plan_doc.goals=[Obj(xy=[.25,0.])]*3
        c.free=np.ones((601,601),dtype=bool)
        c.aim_at=lambda v:dict(edge=.1,yaw=30.,pitch=30.)
        s=c.score('B',[dict(reason='miss',xy=[0.,0.])],False)
        self.assertEqual(s['cost'],3)
        c.free[:]=False
        self.assertIsNone(c.score('B',[dict(reason='miss',xy=[0.,0.])],False))

    def test_defer_only_returns_to_native(self):
        c=self.controller()
        c.phase='repair'
        c.plan=lambda repair:repair
        c.score=lambda *a:dict(net=-1)
        c.finish=lambda why:why
        self.assertEqual(c.advance(),'p1_deferred')
        self.assertEqual(c.exposures,[dict(station='A')])
        self.assertEqual(c.queue,['B','C'])

    def test_when_native_has_no_repair_plan(self):
        c=self.controller()
        c.phase='repair';c.plan=lambda repair:False
        c.finish=lambda why:why
        self.assertEqual(c.advance(),'infeasible')

    def test_log_and_quota(self):
        c=self.controller()
        c._trials={}; c.plan_doc.goals=[Obj(xy=(1.,2.))]*3
        c.boxes=[];c.yolo_boxes=[]
        with patch.object(p.early.Controller,'log',lambda *_,**kw:None):
            p.Controller.log(c,'exposure',slot='B',check={'reason':'no_unique_live_mask'},projected=dict(edge=.1))
            p.Controller.log(c,'station_failure',reason='visibility',station='B')
            self.assertEqual(c._trials['B'][0]['reason'],'miss')
            p.Controller.log(c,'update',info=dict(matched=True,updated=True))
            self.assertEqual(c._seen,c.t)
        self.assertEqual(c.max_station_replacements,2)
