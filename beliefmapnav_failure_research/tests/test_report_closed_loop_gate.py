import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import report_closed_loop_gate as report


UID = "bxsVRursffK:83"
POLICY = "a" * 64
HASHES = {k:"b" * 64 for k in ("observer_sha256","rule_sha256","hook_sha256","prefix_module_sha256")}
ROWS = [{"policy_step":0,"mode":"explore","action":2}, {"policy_step":1,"mode":"explore","action":1}]


def stream(arm, active=True):
    data = [{"kind":"header","schema":1,"uid":UID,"arm":arm,"policy_sha256":POLICY,**HASHES}]
    if active:
        data += [
            {"kind":"spatial_gate","t":1,"qualifies":True,"first_eligible":True,"release":arm=="treatment",
             "prior_actions_sha256":hashlib.sha256(bytes([2])).hexdigest()},
            {"kind":"gate_outcome","t":1,"goal_after_gate":None,"map_reset":True},
            {"kind":"gate_action","t":1,"mode":"explore","action":1},
        ]
    data.append({"kind":"close","steps":2,"completed":True,"spatial_hits":int(active),
                 "first_eligible_step":1 if active else None,"release_count":int(active and arm=="treatment")})
    return data


class ReportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)

    def parse(self, data, arm):
        path = self.directory / (arm + ".jsonl")
        path.write_text("".join(json.dumps(row)+"\n" for row in data), encoding="utf-8")
        return report.parse_gate(path,arm,UID,POLICY,ROWS)

    def arm(self, arm, active=True):
        gate = self.parse(stream(arm, active), arm)
        outcome = dict(success=1,spl=.25,steps=2,distance_to_goal=.02,elapsed_s=2.5,path_m=None)
        return dict(gate=gate, rows=[r.copy() for r in ROWS], metrics={"success":1},
                    selection={k:1 for k in ("legal_views_by_instance_sha256","goal_instances","legal_viewpoints",
                                              "start_position","start_rotation","seed")},
                    outcome=outcome, observed_calls={}, files_sha256={}, gpu=2, dir=self.directory/arm,
                    qwen={"counts":{},"prefix":[]},paired_source_sha256={})

    def test_action_authentication_and_pulse(self):
        original = self.arm("control")
        treated = self.arm("treatment")
        prefix = dict(status="matched_branch_prefix",matched_decisions=1,branch_t=1)
        status, branch = report.match_pair(original,treated,prefix)
        self.assertEqual((status,branch["t"]),("matched_gate",1))
        self.assertTrue(branch["treatment"]["pre"]["release"])
        bad = stream("treatment")
        bad[1]["prior_actions_sha256"] = hashlib.sha256(bytes([3])).hexdigest()
        with self.assertRaisesRegex(ValueError,"history"):
            self.parse(bad,"treatment")
        bad = stream("control")
        bad[1]["release"] = True
        with self.assertRaisesRegex(ValueError,"Pulse"):
            self.parse(bad,"control")
        bad = stream("treatment")
        bad[3]["action"] = 3
        with self.assertRaisesRegex(ValueError,"action"):
            self.parse(bad,"treatment")

    def test_zero_gate_requires_complete_identical_trajectories(self):
        original, treated = self.arm("control",False), self.arm("treatment",False)
        prefix = dict(status="matched_no_trigger",matched_decisions=2,branch_t=None)
        self.assertEqual(report.match_pair(original,treated,prefix),("matched_zero_trigger",None))
        treated["rows"][1]["action"] = 3
        with self.assertRaisesRegex(ValueError,"Actions or modes"):
            report.match_pair(original,treated,prefix)
        bad = stream("control",False)
        bad[-1]["completed"] = False
        with self.assertRaisesRegex(ValueError,"footer"):
            self.parse(bad,"control")

    def test_matches_actual_prefix_file_protocol(self):
        from closed_loop_prefix import compare_files
        original, treated = self.arm("control"), self.arm("treatment")
        prefix_rows = [
            {"phase":"header","uid":UID,"schema":1},
            {"phase":"begin","t":0,"groups":{"rgb":"abc"}},
            {"phase":"finish","t":0,"groups":{"issued":2}},
            {"phase":"begin","t":1,"groups":{"rgb":"def"}},
            {"phase":"branch","t":1,"groups":{"gate":"witness"}},
            {"phase":"footer","completed":1,"branch_t":1,"open_step":None,"gaps":[]},
        ]
        control_path = self.directory / "ctrl.prefix"
        treatment_path = self.directory / "treatment.prefix"
        for path in (control_path,treatment_path):
            path.write_text("".join(json.dumps(r)+"\n" for r in prefix_rows),encoding="utf-8")
        prefix = compare_files(control_path,treatment_path)
        self.assertEqual(report.match_pair(original,treated,prefix)[0],"matched_gate")
        prefix_rows[1]["groups"]["rgb"] = "xyz"
        treatment_path.write_text("".join(json.dumps(r)+"\n" for r in prefix_rows),encoding="utf-8")
        prefix = compare_files(control_path,treatment_path)
        self.assertEqual(report.match_pair(original,treated,prefix)[0],"prefix_mismatch")
        self.assertEqual(prefix["first_difference"],{"phase":"begin","t":0,"groups":["rgb"]})

    def test_divergent_prefix_keeps_observed_outcomes_without_treatment_estimate(self):
        control, treatment = self.arm("control"), self.arm("treatment")
        prefix = types.SimpleNamespace(compare_files=lambda *_:dict(status="prefix_diverged",branch_t=None))
        native = dict(replay_path_length_m=5.,actions_sha256=hashlib.sha256(bytes([3])).hexdigest())
        master = dict(metrics_json=json.dumps(dict(success=0.,spl=0.,distance_to_goal=1.2)),action_print_count="1")
        with patch.object(report,"validate_arm",side_effect=[control,treatment]), patch.dict(sys.modules,{"closed_loop_prefix":prefix}):
            result = report.evaluate(UID,(control["dir"],treatment["dir"]),master,native,False)
        self.assertEqual(result["status"],"prefix_mismatch")
        self.assertEqual([a["outcome"]["success"] for a in result["arms"].values()],[1,1])
        self.assertEqual(result["history"]["success"],0)
        self.assertNotIn("paired_difference",result)

    def test_qwen_pre_gate_requests_match_by_content_occurrence_and_return(self):
        path = self.directory / "draws"
        request = hashlib.sha256(b"request").hexdigest()
        seed = int.from_bytes(hashlib.sha256(f"{UID}/100/{request}/0".encode()).digest()[:4],"big") >> 1
        row = dict(request_sha256=request,occurrence=0,seed=seed,uid=UID,pre_branch=True,
                   source="local_qwen",response={"content":"yes"})
        path.write_text(json.dumps(row)+"\n",encoding="utf-8")
        a,b = self.arm("control"),self.arm("treatment")
        a["qwen"] = report.qwen_calls(path,"control",UID)
        row["source"] = "identical_prebranch_request"
        path.write_text(json.dumps(row)+"\n",encoding="utf-8")
        b["qwen"] = report.qwen_calls(path,"treatment",UID)
        prefix = dict(status="matched_branch_prefix",matched_decisions=1,branch_t=1)
        self.assertEqual(report.match_pair(a,b,prefix)[0],"matched_gate")
        row["response"] = {"content":"no"}
        path.write_text(json.dumps(row)+"\n",encoding="utf-8")
        b["qwen"] = report.qwen_calls(path,"treatment",UID)
        self.assertEqual(report.match_pair(a,b,prefix)[0],"prefix_mismatch")


if __name__ == "__main__":
    unittest.main()
