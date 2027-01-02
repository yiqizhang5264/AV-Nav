import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_dispute_blind as subject


class DisputeBlindTest(unittest.TestCase):
    def test_no_goal_or_stored_verdict(self):
        v=([2.,3.,4.,0.],[10,12,30,45],b'one')
        w=([3.,3.,5.,0.],[20,22,40,55],b'two')
        packet=subject.packet([v,w])
        data=packet['messages'][0]['content']
        self.assertEqual(data[:3],subject.packet([v])['messages'][0]['content'])
        self.assertEqual(data[0]['text'],subject.judge.PROMPT)
        self.assertEqual(sorted(json.loads(data[3]['text'])),['bbox','pose','view'])
        self.assertFalse(packet['chat_template_kwargs']['enable_thinking'])
        self.assertEqual(packet['temperature'],0)
        with self.assertRaises(ValueError):
            subject.packet([v,w,w])

    def test_independent_classes_and_unique_controls(self):
        def r(uid,cat,gap,version='v'):
            return dict(uid=uid,category=cat,gap=gap,version=version)
        a=[r('a','c',.5),r('b','c',1.),r('d','bed',.8)]
        pool=[r('x','c',1.01),r('wrong','c',.5,'old'),r('y','c',.45),r('z','bed',.9)]
        self.assertEqual(dict(subject.match_controls(a,pool)),{'a':'y','b':'x','d':'z'})
        with self.assertRaises(ValueError):
            subject.match_controls(a,pool[:2])
