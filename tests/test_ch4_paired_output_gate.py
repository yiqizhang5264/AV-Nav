import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest


HERE=Path(__file__).resolve().parents[1]/"research"/"chapter4"
sys.path.insert(0,str(HERE))
from canonical_output_gate import compare


def put(path,name,object_):
    (path/name).write_text(json.dumps(object_,sort_keys=True),encoding="utf8")


def fixture(path,compact):
    path.mkdir()
    put(path,"identity.json",dict())
    put(path,"launch.json",dict())
    put(path,"outcome.json",dict(steps=1,identity="scene:1",action_sha256="a",action_mode_sha256="b",metrics={"success":1}))
    put(path,"prefix.jsonl",dict(t=0,action=0,pre={"rgb":"a","depth":"b","gps":"c","compass":"d"},elapsed_s=5 if compact else 10))
    put(path,"draws.jsonl",dict(t=0,seed=41,request="r",answer_sha256="yes",elapsed_s=2 if compact else 1))
    put(path,"output_trace.json",dict(suppressed=int(compact),records=[dict(frame=0,rng_torch_cpu="same",elapsed_s=.2 if compact else 4)],
                                       reviews=[{"frame":0,"answer":"yes"}]))
    (path/"final_result.txt").write_text("completed",encoding="utf8")


class CanonicalOutputGateTests(unittest.TestCase):
    def test_elapsed_only_variation_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            a,b=Path(tmp)/"a",Path(tmp)/"b"
            fixture(a,False);fixture(b,True)
            self.assertTrue(compare(a,b)["passed"])

    def test_same_actions_with_changed_rng_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            a,b=Path(tmp)/"a",Path(tmp)/"b";fixture(a,False);fixture(b,True)
            data=json.loads((b/"output_trace.json").read_text())
            data["records"][0]["rng_torch_cpu"]="different";put(b,"output_trace.json",data)
            self.assertFalse(compare(a,b)["checks"]["state"])

    def test_matching_actions_with_different_seed_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            a,b=Path(tmp)/"a",Path(tmp)/"b";fixture(a,False);fixture(b,True)
            data=json.loads((b/"draws.jsonl").read_text());data["seed"]+=1;put(b,"draws.jsonl",data)
            self.assertFalse(compare(a,b)["checks"]["qwen_seeded_requests"])
