import json
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_p0value as v
import ch4_p0value_audit as a
import ch4_p0value_summary as s

G=dict(center=[2.,0.],size=[1.,1.,1.],height=.88,bottom_z_m=.1,tangent=[0.,1.],front=[-1.,0.])
S=dict(xy=[0.,0.],yaw=0.,pitch=0.,edge=.1,bbox=[190,140,450,450])


def fake():
    check=dict(valid=False,reason='no_unique_live_mask',geometry_before_binding=True,
               supported=1.,in_frame=1.,n=500)
    return [dict(t=0,event='obs',**S,boxes=[]),
            dict(t=0,event='trigger',track='i'),
            dict(t=0,event='round',track='i',rid=1,start=0,budget=96),
            dict(t=3,event='obs',**S,boxes=[]),
            dict(t=3,event='review_yolo',ran=True,boxes=[]),
            dict(t=3,event='exposure',name='fail',slot='A',check=check,projected=S),
            dict(t=3,event='station_failure',station='A',reason='visibility'),
            dict(t=3,event='proposal',track='i',rid=1,repair=True,geometry=G,
                 plan=dict(goals=[dict(xy=[0.,0.])]),report=dict(shots={'A':S})),
            dict(t=3,event='station_order',queue=['A']),
            dict(t=3,event='route',goal=[0.,0.],points=[[.25,0.],[0.,0.]])]


class P0Test(unittest.TestCase):
    def test_ranking_and_fork(self):
        self.assertEqual(s.auc([(1,1),(1,0),(2,1)]),.75)
        self.assertIsNone(s.auc([(1,1)]))
        rows=[dict(cuts={'protected':0},items=[1,2]),dict(cuts={'protected':None},items=[3])]
        self.assertEqual([d for _,d in s.selected(rows,'protected')],[1])

    def test_novelty_changes_and_duplicate_invariance(self):
        past=[dict(pose=S,q=1.)]
        same=v.acquisition(G,S['xy'],S,past)
        opposite=v.acquisition(G,[4.,0.],dict(S,yaw=180.),past)
        self.assertAlmostEqual(same['gain'],0.)
        self.assertGreater(opposite['novelty'],.9)
        self.assertEqual(opposite,v.acquisition(G,[4.,0.],dict(S,yaw=180.),past*4))

    def test_camera_rejects_back(self):
        self.assertEqual(v.visibility(G,v.patches(G),dict(S,yaw=180.)).sum(),0)
        self.assertAlmostEqual(sum(v.patches(G)[2]),6.)

    def test_prefix_only_and_protection(self):
        e=fake()
        d,_=v.entry(e,9)
        self.assertTrue(d['defer']['protected'])
        self.assertEqual(d['planned'],14)
        e.append(dict(event='stop_approved',t=4))
        self.assertEqual(d,v.entry(e[:10],9)[0])
        with self.assertRaises(AssertionError):
            v.entry(e,9)
        e[4]['ran']=False
        self.assertFalse(v.entry(e[:10],9)[0]['defer']['protected'])
        e[4]['ran']=True
        e[3]['native_cloud']=True
        self.assertFalse(v.entry(e[:10],9)[0]['defer']['protected'])

    def test_nothing_collected_not_an_automatic_waste(self):
        e=fake()
        d,_=v.entry(e,9)
        m=dict(t=3,event='override',action=2)
        r=dict(event='return_to_native',reason='station_retry_exhausted',t=4)
        failure=dict(t=4,event='station_failure')
        h=e+[m,dict(event='review_yolo',t=4,ran=True,boxes=[]),failure,r]
        self.assertTrue(a.grade(h,9,d,[0,0,0,2])['strict'])
        self.assertFalse(a.grade(h+[dict(t=4,event='handback_filter')],9,d,[0,0,0,2])['strict'])
        self.assertFalse(a.grade(e+[m,failure,r],9,d,[0,0,0,2])['strict'])
        self.assertFalse(a.grade(h,9,d,[0,0,0,3])['strict'])
        self.assertFalse(a.grade(h[:-1],9,d,[0,0,0,2])['strict'])
        for sig in [dict(event='review',verdict='negative'), dict(event='update',info={'updated':True}),
                    dict(event='stop_approved'),dict(event='native_bound'),dict(event='object_rejected'),
                    dict(event='obs',boxes=[1]),dict(event='axis_trial')]:
            self.assertFalse(a.grade(h[:-1]+[dict(t=4,**sig),r],9,d,[0,0,0,2])['strict'])

    def test_exposure_and_submission_are_distinct(self):
        e=fake()
        d,_=v.entry(e,9)
        e.extend([dict(t=3,event='override',action=1),
                  dict(t=4,event='exposure',name='image',check={'valid':True},projected=S),
                  dict(t=4,event='review_request',views=[dict(name='image')])])
        self.assertEqual(a.grade(e,9,d,[0,0,0,1])['nsent'],0)
        e.append(dict(t=4,event='semantic_request'))
        self.assertEqual(a.grade(e,9,d,[0,0,0,1])['nsent'],1)
        self.assertFalse(a.grade(e,9,d,[0,0,0,1])['strict'])

    def test_trigger_frame_votes_and_reference_order(self):
        e=fake()
        e.insert(1,dict(t=0,event='native_bound',votes={'0':'yes'}))
        self.assertEqual(v.entry(e,10)[0]['protect'],'existing_review')
        e[1]['votes']['0']='no'
        self.assertEqual(v.entry(e,10)[0]['protect'],'none')
        d,_=v.entry(e,10)
        policy=a.grade(e+[dict(t=3,event='review',verdict='positive')],10,d,[1]*5)
        self.assertFalse(policy['rejection'])
        self.assertIsNone(policy['actual'])

    def test_unavailable_information_preserves_policy(self):
        e=fake()
        e[7]['repair']=False
        self.assertFalse(any(v.decide(dict(stage='first')).values()))
        e[9]['points']=[]
        self.assertIsNone(v.entry(e,9)[0])
