import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from compare_aa_sentinels import compare, divergence, invalidations, observer_report, read_stdout


TRACE="""self.navigation_steps: 20
Step: 0 | Mode: navigate | Action: 2
Reach_stair_centroid: False
have the target object? True
self.navigation_steps: 21
invalid navigation goal, explore
Step: 1 | Mode: explore | Action: 3
episode_stats: {'success': 0.0}
Episode 83 in scene bxsVRursffK failed due to 'timeout'.
"""


class SentinelComparison(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.log=self.root/"stdout.log"
        self.log.write_text(TRACE)
        self.rows,self.stats,self.failed=read_stdout(self.log)

    def test_actual_cycle_order_and_counter(self):
        self.assertEqual(self.stats,[{"success":0.0}])
        self.assertEqual(self.failed,[("83","bxsVRursffK","timeout")])
        event=invalidations(self.rows)[0]
        self.assertTrue(event["canonical_sequence"] and event["previous_step_printed_20"])
        self.assertEqual(self.rows[0]["events"][-1]["event"],"stair_centroid_post")
        self.assertEqual(event["preceding_map_true_lf"],4)

    def test_divergence_ignores_source_line_shift_separates_scalars_and_actions(self):
        other=self.root/"second.log"
        other.write_text("\n"+TRACE.replace("steps: 20","steps: 19").replace("Action: 3","Action: 1"))
        new=read_stdout(other)[0]
        self.assertIsNone(divergence(self.rows,new,"event_names"))
        self.assertEqual(divergence(self.rows,new,"event_names_and_values")["step"],0)
        self.assertEqual(divergence(self.rows,new,"action")["step"],1)
        self.assertEqual(divergence(self.rows,new[:1],"mode")["kind"],"length_or_partial_run")
        p=compare({"H":dict(rows=self.rows,complete=True),"A0":dict(rows=new[:1],complete=False)})
        self.assertNotIn("success_delta",p["H_vs_A0"])

    def test_observer_counts_alignment_and_invalidation(self):
        p=self.root/"observer.jsonl"
        header=dict(uid="u",schema=1,source_sha256={"vlfm.policy.base_objectnav_policy":"h"})
        rows=[dict(t=r["policy_step"],mode=r["mode"],action=r["action"],events=[{"kind":"lookup"}]) for r in self.rows]
        rows[0]["events"] += [dict(kind="mask",source=1),dict(kind="append",source=1)]
        rows[1]["events"] += [dict(kind="near_limit",best=dict(source_ids=[1]))]
        def write(steps):
            p.write_text("".join(json.dumps(s)+"\n" for s in [header,*steps]))
        write(rows)
        result=observer_report(p,"u","h",self.rows)
        self.assertTrue(result["valid"])
        self.assertEqual(result["at_invalidations"][0]["selected_mask_lineage"][0]["step"],0)
        write(rows[:1])
        self.assertFalse(observer_report(p,"u","h",self.rows)["valid"])
        write([rows[0],*rows])
        errors=observer_report(p,"u","h",self.rows)["errors"]
        self.assertTrue(any("extra" in e for e in errors))
        self.assertTrue(any("mismatch" in e for e in errors))


if __name__=="__main__":
    unittest.main()
