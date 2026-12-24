import csv
from io import StringIO
import sys
import tempfile
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_pitch92 as s


class TestPitchQueue(unittest.TestCase):
    def test_only_matched_pairs_include_success_to_failure(self):
        old={str(i):dict(success=v,spl=v*.4,path='old',side_unknown_fraction=.005)
             for i,v in enumerate([1,0,1,0,0,1])}
        new=[dict(uid=str(i),success=v,spl=v*.3,pitch_steps=[],occlusion=0,triggers=0,
                  steps=500,stop_source='x',reason='x',path='new')
             for i,v in enumerate([0,1,1,0,1])]
        out=s.stats(new,old)
        self.assertEqual([out[k] for k in ('verified','success','previous_success','newly_recovered',
                         'regressed','retained','both_failed','net','zero_trigger')],[5,3,2,2,1,1,1,1,5])
        self.assertAlmostEqual(out['previous_spl'],.16)
        self.assertAlmostEqual(out['spl'],.18)
        with self.assertRaises(ValueError):s.stats(new+new[:1],old)
        rows=[dict(episode_uid=u,global_index=u,target_category='chair',failure_reason='false_negative',
                   policy_diff=0) for u in old]
        paired=list(csv.DictReader(StringIO(s.paired(rows,{x['uid']:x for x in new},old))))
        self.assertEqual(paired[-1]['transition'],'pending')
        self.assertEqual(paired[-1]['new_success'],'')
        self.assertEqual(paired[0]['transition'],'1->0')
        self.assertIsNone(s.stats([],old)['sr'])

    def test_suppress_retries_when_terminal_evidence_exists(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            (d/'final_result.txt').touch()
            self.assertFalse(s.terminal_evidence(d))
            f=d/'prefix.jsonl'
            for content,terminal in [('{"action": 1}\n',False),('{"action": 0}\n',True),
                                    ('{"action": 1}\n'*500,True),('{"action":',True)]:
                f.write_text(content)
                self.assertEqual(s.terminal_evidence(d),terminal)
            f.write_text('')
            (d/'outcome.json').touch()
            self.assertTrue(s.terminal_evidence(d))

    def test_avoid_busy_or_starting_peer(self):
        a=dict(ram_gib=90,disk_gib=200,load=16,gpus={1:(19500,63)},peer_worker_ages={1:[800]})
        self.assertTrue(s.eligible(1,a))
        for ages in ([45],[400,500],[]):
            self.assertFalse(s.eligible(1,dict(a,peer_worker_ages={1:ages})))
        self.assertFalse(s.eligible(1,dict(a,gpus={1:(16000,5)})))
        self.assertFalse(s.eligible(1,dict(a,disk_gib=10)))
