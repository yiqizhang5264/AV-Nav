"""Regression checks for the live evidence controller, without starting services."""
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_evidence as active
import ch4_sector_live as live
from ch4_sector_review import Plan, Station


def goal(x):
    return Station((x,0.),0.,1.,.1,True)


class Trial(active.Controller):
    def __init__(self):
        self.uid='test'
        self.round=3
        self.track='track'
        self.plan_doc=Plan(self.uid,self.track,'chair',self.round,1,(-45.,0.,45.),
                           tuple(map(goal,[0.,1.,3.])),('A','B','C'),('A','B','C'))
        self.invalid=[]
        self.failed_poses=[]
        self.queue=['B','C']
        self.exposures=[dict(station='A',pose=[0.,0.,0.,0.],t=2,plan_key=self.plan_doc.key)]
        self.attempt=1
        self.xy=np.array([0.,0.])
        self.pitch=self.yaw=0.
        self.t=3
        self.begin=1
        self.available=96
        self.phase='trip'
        self.logbook=[]
        self.g={'center':np.zeros(2),'height':.88}
        self.fitted=set()
        self.mode='stable_route'
        self.captures={}
        self.policy=SimpleNamespace(_climb_stair_over=True,_obstacle_map=SimpleNamespace())
        self.relax=False
        self.archived=0
        self.boxes=[]
        self.proposed=0

    def log(self,event,**kw):
        self.logbook.append(dict(event=event,**kw))

    def archive(self):
        self.archived+=1

    def proposal(self,repair):
        self.proposed+=1
        return replace(self.plan_doc,goals=(goal(-1),goal(1.+self.proposed*.5),goal(5))),None,{}

    def motor(self,goal,face,terminal):
        return 1


class StationRetries(unittest.TestCase):
    def setUp(self):
        self.c=Trial()
        aim=patch.object(live.local,'aim',return_value={'yaw':0.,'pitch':0.})
        aim.start()
        self.addCleanup(aim.stop)

    def test_geometry_then_actual_clip_then_exhaustion(self):
        c=self.c
        self.assertEqual(c.failure('geometry_changed'),1)
        self.assertEqual(c.attempt,2)
        c.xy=np.array([1.6,.1])
        c.pitch=-30.
        self.assertEqual(c.failure('visibility'),4)
        self.assertEqual((c.attempt,c.phase,c.proposed),(3,'repair',1))
        c.pitch=0.
        self.assertEqual(c.decide(),1)
        self.assertEqual((c.attempt,c.proposed),(3,2))
        self.assertEqual([s.xy for s in c.plan_doc.goals],[(0.,0.),(2.,0.),(3.,0.)])
        self.assertEqual(c.exposures,[dict(station='A',pose=[0.,0.,0.,0.],t=2,plan_key=c.plan_doc.key)])
        self.assertEqual(len(c.invalid),3)
        self.assertEqual(len(c.failed_poses),1)
        self.assertEqual((c.round,c.begin,c.available),(3,1,96))
        self.assertIsNone(c.failure('actual_stand'))
        self.assertEqual((c.archived,c.phase,c.proposed),(1,'native',2))
        self.assertEqual(c.logbook[-1]['reason'],'station_retry_exhausted')
        self.assertEqual([e['replacements_left'] for e in c.logbook if e['event']=='station_failure'],[2,1,0])

    def test_same_reason_has_two_replacements(self):
        c=self.c
        for _ in range(2):
            self.assertEqual(c.failure('route_or_safety'),1)
        self.assertIsNone(c.failure('route_or_safety'))
        self.assertEqual(c.proposed,2)

    def test_switch_station_resets_attempt(self):
        c=self.c
        c.attempt=3
        c.xy=np.array([1.,0.])
        c.frames=[(None,None,None)]
        c.points=np.zeros((2,3))
        c.f=388.
        c.rgb=np.zeros((480,640,3),np.uint8)
        c.dst=unittest.mock.MagicMock()
        volume=SimpleNamespace(navigation=lambda *a:(None,np.array([c.xy])))
        with patch.object(live.local,'_keys',return_value=([],[])), \
                patch.object(live.local,'_Volume',return_value=volume), \
                patch.object(live,'check_shot',return_value={'valid':True}), \
                patch.object(live.tg,'frame',return_value={'bbox':[5,5,25,25]}), \
                patch.object(c,'reconsider_at_station',return_value=False):
            self.assertEqual(c.advance(),1)
        self.assertEqual((c.queue,c.attempt),(['C'],1))
        self.assertEqual(len(c.exposures),2)
        self.assertTrue(c.exposures[-1]['name'].endswith('_B_3_t3'))

    def test_action_cap_and_empty_pool_do_not_force_a_new_attempt(self):
        c=self.c
        c.phase='repair'
        c.t=c.begin+c.available
        self.assertIsNone(c.decide())
        self.assertEqual(c.logbook[-1]['reason'],'budget')
        self.assertEqual(c.proposed,0)
        c=Trial()
        with patch.object(c,'proposal',return_value=(None,None,{'reason':'no_observed_clear_view'})):
            self.assertIsNone(c.failure('visibility'))
        self.assertEqual(c.logbook[-1]['reason'],'infeasible')

    def test_incomplete_three_station_plan_cannot_downgrade_or_dock(self):
        c=self.c
        c.points=np.zeros((2,3))
        c.exposures[0]['rgb_sha256']='picture'
        c.captures={2:('picture',{})}
        with patch.object(c,'dock',side_effect=AssertionError),patch.object(live,'call',side_effect=AssertionError):
            self.assertIsNone(c.verify())
        self.assertFalse(c.authorized)
        self.assertEqual(c.logbook[-1]['reason'],'insufficient_views')
        self.assertEqual(c.phase,'native')

    def test_legacy_controller_limit_unchanged(self):
        self.assertEqual(live.Controller.max_station_replacements,1)
        self.assertEqual(active.Controller.max_station_replacements,2)
