from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import ch4_remaining as r


class Continuation(unittest.TestCase):
    def setUp(self):
        self.roster = [dict(episode_uid=u, global_index=i, baseline_success=int(i==1),
                            baseline_spl=0.3 if i==1 else 0.)
                       for i,u in enumerate(["a:0","b:0","b:1"])]
        self.lookup = {v["episode_uid"]:v for v in self.roster}
        self.prior = [dict(uid="b:1",success=1,spl=.75,side_unknown_fraction=0.0),
                      dict(uid="a:0",success=0,spl=0,side_unknown_fraction=.005)]
        self.result = dict(uid="b:0",success=0,spl=0,side_unknown_fraction=.005,
                           source_tag="did_not_fail",contradictions=0,switches=0)

    def test_remaining_by_uid(self):
        self.assertEqual(r.select(self.roster,self.prior),[self.roster[1]])
        for bad in (self.prior*2, self.prior+[dict(uid="x:2")]):
            with self.assertRaises(ValueError):
                r.select(self.roster,bad)
        with self.assertRaises(ValueError):
            r.select([self.roster[0],dict(self.roster[1],global_index=0)],[])

    def test_weight_by_episode_including_zero_and_crossovers(self):
        out = r.compare(self.prior+[self.result],self.lookup)
        self.assertAlmostEqual(out["sr"],1/3)
        self.assertAlmostEqual(out["spl"],.25)
        self.assertEqual([out[f] for f in ("recovered","regressed","net")],[1,1,0])
        self.assertIsNone(r.compare([],self.lookup)["spl"])
        for bad in (self.prior*2,[dict(self.result,spl=.1)],[dict(self.result,spl=float("nan"))]):
            with self.assertRaises(ValueError):
                r.metrics(bad)

    def test_progress_only_completed(self):
        with tempfile.TemporaryDirectory() as d,patch("builtins.print"):
            root=Path(d)
            b=r.Remaining(root,[self.roster[1]],[3],self.prior,self.lookup)
            b.todo.popleft()
            b.event(3,"running",uid="b:0")
            self.assertEqual(r.read(root/"progress.json")["overall_verified"],2)
            b.results["b:0"]=self.result
            b.event(3,"verified",uid="b:0")
            b.event(3,"released")
            p=r.read(root/"progress.json")
            self.assertEqual(p["overall_total"],3)
            self.assertEqual(p["overall_spl"],.25)
            self.assertEqual(p["by_threshold"]["0.005"]["verified"],2)
            self.assertEqual(len(r.lines(root/"cumulative.jsonl")),1)

    def test_headroom(self):
        state = dict(free_ram_gib=300,free_disk_gib=600,load=44)
        self.assertFalse(r.ready(12375,False,state))
        self.assertTrue(r.ready(17000,False,state))
        self.assertTrue(r.ready(11000,True,state))
        self.assertFalse(r.ready(9000,True,state))
        self.assertFalse(r.ready(18000,False,dict(state,free_disk_gib=50)))
        self.assertFalse(r.ready(18000,False,dict(state,load=115)))

    def test_port_partitions(self):
        with patch.object(r.b,'pair_port',side_effect=lambda pool:set(pool)):
            p = [r.Lane(None,i).vision_base() for i in range(4)]
            self.assertEqual(len(set.union(*p)),4000)

    def test_empty_result_on_interruption_vs_finished_trial(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'final_result.txt').touch()
            trace = root/'prefix.jsonl'
            trace.write_text('{"action":1}\n'*396)
            self.assertFalse(r.b.terminal_evidence(root))
            trace.write_text('{"action":1}\n'*500)
            self.assertTrue(r.b.terminal_evidence(root))
            trace.write_text('{"action":0}\n')
            self.assertTrue(r.b.terminal_evidence(root))
            trace.write_text('{"action":1}\n')
            (root/'outcome.json').touch()
            self.assertTrue(r.b.terminal_evidence(root))
