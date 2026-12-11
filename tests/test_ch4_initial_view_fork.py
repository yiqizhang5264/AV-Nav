import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from research.chapter4.initial_view_fork import install


class Token(int):
    def to(self,device):return self


class Input:
    def __init__(self,val):self.arr=np.array([val],dtype=np.uint8)
    def detach(self):return self
    def cpu(self):return self
    def contiguous(self):return self
    def numpy(self):return self.arr


class PreludeTests(unittest.TestCase):
    def test_extra_motion_preserves_number_of_native_initialization_actions(self):
        class Native:
            device="cpu"
            _num_steps=0
            native_actions=0
            def act(self,observations):
                value=self._initialize()
                self._num_steps+=1
                return value
            def _initialize(self):
                self.native_actions+=1
                return 2
        mods={"vlfm.policy.base_objectnav_policy":SimpleNamespace(TorchActionIDs_plook=SimpleNamespace(
                    MOVE_FORWARD=Token(1),TURN_LEFT=Token(2),TURN_RIGHT=Token(3))),
              "vlfm.policy.habitat_policies":SimpleNamespace(HabitatMixin=Native)}
        with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,mods):
            root=Path(tmp)
            spec=root/"spec.json"
            spec.write_text(json.dumps(dict(source_rgb=hashlib.sha256(bytes([7])).hexdigest(),commands=[3,1])))
            install(spec,root)
            p=Native()
            actions=[p.act({"rgb":Input(v)}) for v in (1,7,8,9)]
            self.assertEqual(actions,[2,3,1,2])
            self.assertEqual(p.native_actions,2)
            events=[json.loads(s) for s in (root/"initial_fork.jsonl").read_text().splitlines()]
            self.assertEqual([v["event"] for v in events],["trigger","prelude_action","prelude_action","post_prelude"])
            self.assertEqual(events[-1]["rgb"],hashlib.sha256(bytes([9])).hexdigest())
