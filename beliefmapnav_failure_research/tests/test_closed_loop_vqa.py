import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from closed_loop_vqa import install


class CoupledVQATest(unittest.TestCase):
    def test_replay_only_identical_prebranch_request_and_preserve_draw_seed(self):
        inputs=[]
        class Response:
            def __init__(self, v):
                self.v=v
            def model_dump(self, mode):
                return dict(v=self.v)
            @classmethod
            def model_validate(cls, obj):
                return cls(obj["v"])
        class API:
            def create(self, **kwargs):
                inputs.append(kwargs)
                return Response(len(inputs))
        mods={k:ModuleType(k) for k in ("openai.resources.chat.completions","openai.types.chat")}
        mods["openai.resources.chat.completions"].Completions=API
        mods["openai.types.chat"].ChatCompletion=Response
        original=API.create
        env=dict(OPENAI_BASE_URL="http://127.0.0.1:16360/v1",BELIEFMAPNAV_LLM_MODEL="model")
        context=SimpleNamespace(gate=SimpleNamespace(first=None))
        req=dict(model="model",messages=[{"content":"same"}])
        with tempfile.TemporaryDirectory() as d, patch.dict(sys.modules,mods), patch.dict(os.environ,env):
            a,b=Path(d)/"ep_control",Path(d)/"ep_treatment"
            a.mkdir()
            b.mkdir()
            install(a,"control","scene:1",context)
            self.assertEqual(API().create(**req).v,1)
            self.assertEqual(API().create(**req).v,2)
            API.create=original
            install(b,"treatment","scene:1",context)
            self.assertEqual(API().create(**req).v,1)
            context.gate.first=4
            self.assertEqual(API().create(**req).v,3)
            self.assertEqual(inputs[1]["seed"],inputs[2]["seed"])
            self.assertNotEqual(inputs[0]["seed"],inputs[1]["seed"])
            rows=[json.loads(x) for x in (b/"qwen_draws.jsonl").read_text().splitlines()]
            self.assertEqual([x["source"] for x in rows],["identical_prebranch_request","local_qwen"])
            self.assertNotIn("messages",rows[0])
