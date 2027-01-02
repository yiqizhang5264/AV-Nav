import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_opportunity as q


def history(x):
    return dict(xy=(x,0.),miss=True,occluded=np.array([True,False]),outside=np.zeros(2,bool),
                supported=np.array([False,True]),width=100.,sides=np.zeros(4,bool))


def option(gain,steps,unknown=0.):
    return dict(gain=gain,planned=steps,unknown=unknown,utility=gain-steps/40,affordable=steps<=40)


class OpportunityTests(unittest.TestCase):
    def test_no_first_miss_exit(self):
        bad=[option(0,11)]
        h=[history(0)]
        self.assertEqual(q.select(bad,h,True,False,True),('keep',0))
        h.append(history(.25))
        self.assertEqual(q.select(bad,h,True,False,True),('defer',None))
        for sole,guard,all_routes in [(False,False,True),(True,True,True),(True,False,False)]:
            self.assertEqual(q.select(bad,h,sole,guard,all_routes),('keep',0))
        for unresolved in [[bad[0],None],[option(0,12,.01)]]:
            self.assertEqual(q.select(unresolved,h,True,False,True),('keep',0))
        self.assertEqual(q.select(bad,[history(0),history(0)],True,False,True),('keep',0))

    def test_switch_before_exit(self):
        h=[history(0),history(.25)]
        op=[option(0,10),option(.6,4)]
        self.assertEqual(q.select(op,h,True,False,True),('replace',1))
        self.assertEqual(q.select(op,h,True,True,True),('keep',0))
        self.assertEqual(q.select([op[1],op[1]],h,True,False,True),('keep',0))

    def test_data_bound(self):
        self.assertIsNone(q.sample_surface(np.zeros((50,3))))
        p=np.c_[np.arange(150),np.zeros((150,2))]
        self.assertEqual(len(q.sample_surface(p)),128)
        d=np.full((480,640),2.)
        p=np.array([[0.,0.,2.],[0.,0.,2.5],[50.,0.,2.],[0.,0.,1.]])
        w=q.weights(p,(np.zeros(3),np.eye(3),d),320)
        np.testing.assert_equal(w['supported'],[True,False,False,False])
        np.testing.assert_equal(w['occluded'],[False,True,False,False])
        np.testing.assert_equal(w['outside'],[False,False,True,False])
        d[:]=np.nan
        self.assertFalse(q.weights(p,(np.zeros(3),np.eye(3),d),320)['occluded'].any())

    def test_no_credit_for_unknown(self):
        g=dict(center=np.array([2.,0.]),height=1.,size=[1.,.6,1.],focal=320.,
               tangent=[0.,1.],front=[1.,0.])
        p=np.array([[2.,0.,1.],[2.,.3,1.]])
        shot=dict(yaw=0.,pitch=0.,bbox=[0,0,100,100])
        def result(unknown):
            vol=SimpleNamespace(trace=lambda *a:(np.zeros(2,bool),np.full(2,unknown)))
            return q.gain(g,p,vol,[history(0)],np.zeros(2),shot)
        self.assertEqual(result(True)['gain'],0.)
        self.assertEqual(result(False)['relief'],1.)
        self.assertEqual(result(False)['gain'],1.)

    def test_rotations_cost_actions(self):
        obs=dict(xy=(0,0),yaw=0,pitch=0)
        plan=q.priced(dict(gain=.8),obs,[(-.125,.216506)],dict(yaw=-30,pitch=0),40,2.)
        self.assertEqual((plan['forward'],plan['turns'],plan['direct'],plan['planned']),(1,9,2,10))
        self.assertTrue(plan['affordable'])

    def test_live_routes_are_screened(self):
        try:
            import ch4_opportunity_live as c
        except ImportError as e:
            self.skipTest(str(e))
        self.assertTrue(issubclass(c.Guard,c.guard.Controller))
        self.assertTrue(issubclass(c.Name,c.name_live.Controller))
        obj=object.__new__(c.Name)
        obj.g=dict(center=np.array([2.,0.]),front_yaw_deg=0.)
        obj.xy=np.array([0.,0.])
        obj.queue=['A']
        obj.exposures=[]
        obj.plan_doc=SimpleNamespace(refs=(180.,-90.,0.))
        obj.failed_poses=[]
        obj.landing_windows={'A':(np.zeros(2),None)}
        allowed=[(.25,0.),(.5,0.),(.75,0.),(.5,.25),(.5,-.25),(.75,.25)]
        obj.landing_cells={'A':{c.route.cell(x)for x in allowed}}
        obj.aim_at=lambda x:dict(yaw=0,pitch=0)
        self.assertFalse(obj._can_land('A',np.array([.8,1.])))
        obj.failed_poses=[(np.asarray(allowed[0]),0,0)]
        self.assertFalse(obj._can_land('A',np.asarray(allowed[0])))
        pool,complete=obj._pool('A',np.asarray(allowed[0]))
        self.assertLessEqual(len(pool),5)
        self.assertTrue(all(c.route.cell(p) in obj.landing_cells['A']for p in pool))
        self.assertFalse(complete)
