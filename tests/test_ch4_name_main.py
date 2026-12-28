from pathlib import Path
import sys, unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_name_main as main


class TestHandoff(unittest.TestCase):
    def setUp(self):
        keys=[str(i) for i in range(2000)]
        self.ref={u:dict(episode_uid=u,baseline_success=0,baseline_spl=0.) for u in keys}
        self.q=dict(rows=list(self.ref.values())[1:],prior_attempts={})
        self.old=[dict(uid='0',success=0,spl=0.)]
        self.audit=[dict(uid='1',success=1,spl=.4)]
        self.s=dict(overall=main.rem.compare(self.old,self.ref),unresolved={'1':'run'},pending=1993)
        self.events=[dict(stage='running',gpu=0,uid='1',attempt=1),
                     dict(stage='infrastructure_or_audit_error',gpu=0,uid='1',retry=False)]
        self.events.extend(dict(stage='running',gpu=k,uid=str(i+2),attempt=1)
                           for i,k in enumerate(main.guard.LANES))

    def test_restored_and_held_not_dispatched(self):
        prior,wait,busy,carry=main.partition(self.q,self.s,self.old,[],self.events,self.audit,self.ref)
        self.assertEqual(self.events[1]['stage'],'infrastructure_or_audit_error')
        self.assertEqual(len(prior),2)
        self.assertEqual(set(busy.values()),set('23456'))
        self.assertEqual(wait,[str(i) for i in range(7,2000)])
        self.assertEqual(carry,{})
        self.assertEqual(main.rem.metrics(prior)['spl'],.2)

    def test_missing_audit_blocked(self):
        with self.assertRaises(ValueError):
            main.partition(self.q,self.s,self.old,[],self.events,[],self.ref)

    def test_double_finish_blocked(self):
        with self.assertRaises(ValueError):
            main.partition(self.q,self.s,self.old,[],self.events,self.audit*2,self.ref)
