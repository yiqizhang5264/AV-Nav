"""Small synthetic terminal traces, independent of Habitat and network services."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_p1_metrics as m


def traces(actions):
    prefix,events = [],[]
    for t,action in enumerate(actions):
        prefix.append(dict(t=t,pre='rgbd'+str(t),gps=[t,0],action=action))
        events.append(dict(event='obs',t=t,boxes=[]))
    return prefix,events


def decision(t,kind):
    return dict(event='p1_decision',t=t,decision=kind,reason='no_box')


class TestAlignment(unittest.TestCase):
    def test_multiple_decisions_same_step(self):
        a,left=traces([1,2,3,0])
        b,right=traces([1,2,1,0])
        right[3:3]=[decision(2,'retry'),decision(2,'switch'),decision(2,'defer')]
        x=m.alignment(a,b,left,right)
        self.assertEqual((x['intervention_t'],x['first_fork'],x['p1_retries']),([2,2],2,1))
        self.assertTrue(x['fork_at_intervention'])
        self.assertFalse(x['fork_before_intervention'])

    def test_no_p1(self):
        a,left=traces([1,2,0])
        b,right=traces([1,1,0])
        right.insert(1,decision(0,'retry'))
        x=m.alignment(a,b,left,right)
        self.assertTrue(x['fork_without_intervention'])
        self.assertIsNone(x['first_intervention'])
        self.assertFalse(x['aligned_intervention'])

    def test_earlier_fork(self):
        a,left=traces([1,2,0])
        b,right=traces([2,2,0])
        right.append(decision(2,'adjust'))
        x=m.alignment(a,b,left,right)
        self.assertTrue(x['fork_before_intervention'])
        self.assertFalse(x['aligned_intervention'])

    def test_input_drift_without_prior_action_drift(self):
        a,left=traces([1,2,0])
        b,right=traces([1,3,0])
        right.insert(2,decision(1,'defer'))
        right[1]['boxes']=[[1,2,3,4]]
        x=m.alignment(a,b,left,right)
        self.assertFalse(x['fork_before_intervention'])
        self.assertFalse(x['aligned_intervention'])
        self.assertFalse(x['fork_at_intervention'])

    def test_ignore_control_continuation_at_same_step(self):
        a,left=traces([1,0])
        b,right=traces([3,0])
        left.insert(1,dict(event='review',t=0,verdict='negative'))
        right.insert(1,decision(0,'adjust'))
        self.assertTrue(m.alignment(a,b,left,right)['fork_at_intervention'])
        left.insert(1,decision(0,'retry'))
        with self.assertRaises(ValueError):
            m.alignment(a,b,left,right)


class TestPairs(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.home=Path(d.name)

    def example(self,uid,arm,history,success,actions,spl):
        run=self.home/uid/arm
        (run/'active').mkdir(parents=True)
        prefix,events=traces(actions)
        if arm=='B':
            events.insert(2,decision(1,'defer'))
        for name,rows in [('prefix',prefix),('active/events',events)]:
            (run/(name+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows))
        (run/'identity.json').write_text(json.dumps(dict(uid=uid)))
        return dict(uid=uid,history=history,old=int(history[1]),main_success=int(history[1]),arm=arm,
                    success=success,spl=spl,steps=len(actions),action_sha256=hashlib.sha256(bytes(actions)).hexdigest(),
                    path=str(run),category='chair',gpu=0,hook='ch4_p1:install' if arm=='B' else 'ch4_early_live:install',
                    travel_m=len(actions)*.25,overrides=1,reviews=1,qwen_calls=2,reason='end',stop_source='native',
                    seconds=1,old_actions_equal=False,exit_t=[])

    def test_group_denominators(self):
        rows=[]
        for uid,g,a,b in [('one','10',0,1),('two','01',1,0),('three','01',0,0),('four','10',1,1)]:
            left=self.example(uid,'A',g,a,[1,2,1,0],a*.5)
            right=self.example(uid,'B',g,b,[1,3,0],b*.6)
            rows.append(m.compare(left,right))
        out=m.strata(rows)
        p=out['overall']
        self.assertEqual((p['rescued'],p['lost'],p['net'],p['saved'],p['triggered_B']),(1,1,0,1,4))
        self.assertAlmostEqual(p['spl_pp'],5)
        self.assertEqual(out['loss31']['historical_gains'],2)
        self.assertEqual(out['loss31']['rescued'],1)
        self.assertEqual(out['gain32']['history_to_failure'],2)
        self.assertEqual(out['gain32']['lost'],1)
        self.assertEqual(out['both_success']['n'],1)
        self.assertIn('B 失败 2 集',m.markdown(out,rows))
        with self.assertRaises(ValueError):
            m.strata(rows+rows)

    def test_empty(self):
        out=m.strata([])
        self.assertEqual(out['overall']['n'],0)
        self.assertNotIn('saved',out['overall'])
        self.assertIn('尚无',m.markdown(out,[]))

    def test_control_receipts(self):
        a=self.example('id','A','10',1,[1,0],.5)
        b=self.example('id','B','10',0,[1,0],0)
        for change in [dict(history='01'),dict(arm='A'),dict(gpu=1),dict(hook=a['hook']),dict(action_sha256='')]:
            with self.assertRaises(ValueError):
                m.compare(a,dict(b,**change))
        (Path(b['path'])/'identity.json').write_text('{}')
        with self.assertRaises(ValueError):
            m.compare(a,b)
