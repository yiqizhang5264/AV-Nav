import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_terminal_controller import terminal_branch
from summarize_module_attribution import anchor_evidence, paired_summary


class ModuleAttributionTests(unittest.TestCase):
    def test_stop_boundaries_and_delegation(self):
        row = dict(action=0,mode="navigate",events=[])
        self.assertEqual(terminal_branch(row,0.6),"navigate_xy_at_most_0.6")
        self.assertEqual(terminal_branch(row,0.61),"navigate_xy_change_below_0.1")
        self.assertEqual(terminal_branch(row,1.0),"navigate_pointnav_delegated")
        row.update(mode="get_close_to_stair",events=[dict(event="frontier_stop_all_floors")])
        self.assertEqual(terminal_branch(row,None),"frontier_all_floors_empty")
        row["action"] = 1
        self.assertEqual(terminal_branch(row,None),"no_STOP")

    def test_strict_lookback_and_evidence_lines(self):
        window = dict(episode_uid="u",anchor_step=6,rows=[])
        for t in range(9):
            events = [dict(event="map_post_true",lf=10*t+1)] if t in (0,5,7) else []
            window["rows"].append(dict(policy_step=t,action_line=10*t+2,events=events,
                derived_signals=["write_returned"] if events else []))
        width,hits=anchor_evidence(window)
        self.assertEqual(width,6)
        self.assertEqual(hits["write_returned"],dict(step=5,action_lf=52,literal=[["map_post_true",51]]))
        window["rows"].pop(4)
        with self.assertRaises(ValueError):
            anchor_evidence(window)

    def test_repeated_controls_and_incomplete_history(self):
        episodes={uid:dict(ever_inside=True,success=int(uid=="s"),anchor_mode="explore",scene_id="a",
                           target_category="chair",stdout_path="log") for uid in ("f1","f2","s")}
        links=[dict(failure_uid=f,success_uid="s",failure_mode="explore",success_mode="explore",
                    scene_id="a",category="chair",stdout_path="log") for f in ("f1","f2")]
        obs={"f1":(2,{}),"f2":(6,{"vqa_reject":1}),"s":(6,{"vqa_reject":1})}
        result=paired_summary(links,episodes,obs)
        self.assertEqual(result["all_links"]["unique_controls"],1)
        self.assertEqual(result["all_links"]["markers"]["vqa_reject"],{"success_only":1,"both":1})
        self.assertEqual(result["both_full_six_decisions"]["markers"]["vqa_reject"],{"both":1})


if __name__=="__main__":
    unittest.main()
