import unittest
import hashlib
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from research.chapter4.paired_metrics import summarize


def queue():
    return [dict(uid=str(i), scene="one" if i<2 else "two", row_sha256="hash"+str(i),cohort="fit")
            for i in range(3)]


def trial():
    result=[]
    for i,source in enumerate(queue()):
        for arm,ss,trigger in [("b",[0,1,0],0),("c",[1,0,1],int(i==2))]:
            result.append(dict(**source,arm=arm,seed=3,status="complete",success=ss[i],
                               spl=0.5*ss[i],trigger_count=trigger,action_count=10+i))
    return result


class TestCh4Metrics(unittest.TestCase):
    def run_pair(self,data):
        return summarize(queue(),data,"b","c",3,100)

    def test_episode_units_reversals_and_zero_triggers(self):
        r=self.run_pair(trial())
        self.assertTrue(r["primary_eligible"])
        self.assertEqual((r["recovered"],r["regressed"]),(2,1))
        self.assertAlmostEqual(r["net_sr_percentage_points"],100/3)
        self.assertAlmostEqual(r["metrics"]["triggered"]["delta"],1/3)
        self.assertEqual(r["metrics"]["triggered"]["n"],3)
        self.assertEqual(r["metrics"]["review_calls"]["n"],0)
        self.assertEqual(r["metrics"]["success"]["delta_scene_bootstrap_95"],[0,1])

    def test_wholly_absent_pair_and_error_are_visible(self):
        rows=trial()[:4]
        rows[0]["status"]="invalid_episode"
        r=self.run_pair(rows)
        self.assertFalse(r["primary_eligible"])
        self.assertIsNone(r["net_sr_percentage_points"])
        self.assertEqual(r["n_registered"],3)
        self.assertEqual(r["n_complete_pairs"],1)
        self.assertEqual(r["missing_by_arm"],{"b":["2"],"c":["2"]})
        self.assertEqual(r["status_by_arm"]["b"]["invalid_episode"],1)

    def test_duplicate_or_mismatched_row_is_rejected(self):
        rows=trial()
        with self.assertRaisesRegex(ValueError,"Duplicate result"):
            self.run_pair(rows+rows[:1])
        rows[-1]["row_sha256"]="wrong"
        with self.assertRaisesRegex(ValueError,"mismatched"):
            self.run_pair(rows)

    def test_seed_and_invalid_metrics_are_rejected(self):
        for change in ({"seed":4},{"trigger_count":-1},{"success":0,"spl":0.8},{"action_count":1.4}):
            rows=trial()
            rows[0].update(change)
            with self.assertRaises(ValueError):
                self.run_pair(rows)

    def test_trigger_missing_differs_from_zero(self):
        rows=trial()
        rows[-1].pop("trigger_count")
        r=self.run_pair(rows)
        self.assertEqual(r["metrics"]["triggered"]["n"],2)
        self.assertEqual(r["metrics"]["triggered"]["mean_candidate"],0)

    def test_different_uids_cannot_duplicate_one_source_row(self):
        src=queue()
        src[1]["row_sha256"]=src[0]["row_sha256"]
        with self.assertRaisesRegex(ValueError,"Duplicate source row hash"):
            summarize(src, [], "b","c",3,10)

    def test_cli_rejects_modified_cohort_under_an_existing_seal(self):
        entry=Path(__file__).resolve().parents[1]/"research"/"chapter4"/"paired_metrics.py"
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            source=root/"fit.jsonl"
            source.write_text("".join(json.dumps(r)+"\n" for r in queue()))
            outputs=root/"results.jsonl"
            outputs.write_text("".join(json.dumps(r)+"\n" for r in trial()))
            h=hashlib.sha256(source.read_bytes()).hexdigest()
            (root/"register.json").write_text(json.dumps({"queues":{"fit":{"file_sha256":h}}}))
            command=[sys.executable,str(entry),"--cohort",str(source),"--results",str(outputs),
                     "--baseline","b","--candidate","c","--seed","3","--draws","20","--output"]
            result=root/"valid.json"
            subprocess.run([*command,str(result)],capture_output=True,check=True)
            self.assertTrue(json.loads(result.read_text())["queue_registration_verified"])
            with source.open("a") as f:
                f.write("\n")
            invalid=root/"changed.json"
            p=subprocess.run([*command,str(invalid)],capture_output=True)
            self.assertNotEqual(p.returncode,0)
            self.assertFalse(invalid.exists())


class TestCh4Allocation(unittest.TestCase):
    def test_balance_with_infeasible_distance_bins(self):
        from research.chapter4.cohort_register import assign_test_slots
        counts={"x":{("a",0):100,("b",0):100},"y":{("a",1):100,("b",1):100}}
        x=assign_test_slots(counts,3,["a","b"],"example")
        self.assertEqual({k:len(v) for k,v in x.items()},{"x":3,"y":3})
        self.assertEqual(Counter(cat for rows in x.values() for _,cat,_ in rows),{"a":3,"b":3})
        self.assertTrue(all(counts[scene][(c,b)] for scene,rows in x.items() for _,c,b in rows))
