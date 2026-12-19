"""The review gate may defer a decision, never override a contrary vote or unsafe pose."""
from pathlib import Path
import unittest,sys,json
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_assoc_policy as policy


class TestGuard(unittest.TestCase):
    def test_no_semantic_override(self):
        body=dict(response_format=dict(json_schema=dict(schema=dict(properties={
            'view_1':{},'view_2':{},'view_3':{},'conflict':{'enum':['yes','no']},
            'verdict':{'enum':['positive','negative','unknown']}}))))
        def decision(v,s):
            obj=dict(view_1=v,view_2='positive',view_3='positive',conflict=s,verdict='positive')
            reply=dict(model=policy.semantic.MODEL,choices=[dict(finish_reason='stop',
                                      message=dict(content=json.dumps(obj)))])
            return policy.verdict(reply,body)[1]
        self.assertEqual(decision('negative','no'),'unknown')
        self.assertEqual(decision('unclear','yes'),'unknown')
        self.assertEqual(decision('partially visible','no'),'positive')

    def test_sparse_and_wrong_round(self):
        dummy=dict(mask=np.ones((4,4),bool))
        self.assertEqual(policy.gate({'A':dummy})[0]['status'],'insufficient')
        self.assertEqual(policy.gate(dict(A=dummy,B=None))[0]['status'],'insufficient')
        c=SimpleNamespace(authorized=True,accepted=('track','key',1),track='track',
                          plan_doc=SimpleNamespace(key='key'),round=2,finish=lambda r:r)
        self.assertEqual(policy.Controller.dock(c),'no_joint_clearance')
        c.accepted=('track','key',2)
        c.available=96
        c.begin=100
        c.t=196
        self.assertEqual(policy.Controller.dock(c),'budget')

    def test_safety_conjunction(self):
        def good(dist=.60,free=True,angle=0,offset=.01,n=25):
            points=np.full((200,3),[dist,0.,0.])
            with patch.object(policy.live,'visible',return_value=(None,np.arange(200)<n)):
                return policy.safety(points,None,None,np.zeros(2),free,angle,offset)['valid']
        self.assertTrue(good())
        for kw in [dict(dist=.349),dict(dist=.851),dict(free=False),dict(angle=-16),dict(offset=.037),dict(n=19)]:
            self.assertFalse(good(**kw))
