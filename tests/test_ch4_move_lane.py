"""Queue transfer tests with no model, simulator or signal calls."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import ch4_move_lane as m


def event(stage,uid,gpu=0,**kwargs):
    return dict(stage=stage,uid=uid,gpu=gpu,**kwargs)


class TransferTest(unittest.TestCase):
    def test_retry_stays_at_tail_and_live_is_reserved(self):
        history=[event("running","a",attempt=1),event("running","b",3,attempt=1),
                 event("verified","a"),event("running","c",attempt=1),
                 event("infrastructure_or_audit_error","c",retry=True),
                 event("waiting_resources",None)]
        wait,active,done,counts=m.replay(list("abcde"),history)
        self.assertEqual((wait,active,done),(["d","e","c"],{3:"b"},{"a"}))
        self.assertEqual(counts["c"],1)

    def test_refuse_invalid_source(self):
        start=event("running","a",attempt=1)
        for other in [event("running","b",attempt=1),event("verified","b"),
                      event("infrastructure_or_audit_error","a",retry=False)]:
            with self.assertRaises(ValueError):
                m.replay(["a","b"],[start,other])

    def test_live_attempt_is_collected_once(self):
        for code in (0,256):
            with tempfile.TemporaryDirectory() as td:
                root=Path(td)
                a=SimpleNamespace(out=root,child_ticks=11)
                row=dict(episode_uid="b",global_index=3,target_category="bed",failure_reason="false_negative",policy_diff=0)
                live=dict(uid="b",attempt=1,run=str(root/"active"))
                snap=({"pid":4},{"verified":89},[{"episode_uid":"d"},{"episode_uid":"c"}],row,live,
                      dict(chat=td,first_call=1),5,{"b":1,"c":1})
                with patch.object(m,"process",return_value=dict(state="Z",parent=4,ticks=11,status=code)), \
                     patch.object(m,"paused"),patch.object(m,"retire") as release, \
                     patch.object(m,"checked",return_value=dict(uid="b",success=1,steps=3,contradictions=0,switches=0)) as collect, \
                     patch.object(m.b.Batch,"work") as next_lane:
                    batch=m.Transfer(a,snap)
                    self.assertEqual(batch.total,3)
                    self.assertEqual(batch.prior_attempts["c"],1)
                    batch.work(1)
                    collect.assert_not_called()
                    batch.work(3)
                    self.assertEqual(next_lane.call_count,2)
                    release.assert_called_once()
                    self.assertEqual(len(batch.results),int(code==0))
                    self.assertEqual([x["episode_uid"] for x in batch.todo],["d","c"]+(["b"] if code else []))
                    self.assertEqual(m.read(root/"progress.json")["overall_total"],92)


if __name__=="__main__":
    unittest.main()
