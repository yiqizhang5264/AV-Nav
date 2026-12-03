import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import select_stage_c_module_windows as audit


def record(uid, success, mode, initial, minimum=.2, scene="a", count=16):
    common = dict(episode_uid=uid, scene_id=scene, target_category="chair", stdout_path=scene+"/stdout")
    source = dict(common, success=str(success), initial_geodesic_distance=str(initial), image_dir=uid+"/images",
                  stdout_start_line="101",stdout_stats_line="999")
    value = .04 if mode else minimum
    trace = [6.,5.,value,value]+[3.5]*(count-4)+[0.]
    op = dict(ever_inside=bool(mode), intervals=[[2,3]] if mode else [], first_step=2 if mode else None,
              boundaries=[dict(first_mode=mode)] if mode else [], min_pre_m=value,min_pre_step=2)
    r = dict(common, success=success, status="aligned", opportunities=op, cached_distance_trace_m=trace,
             action_count=count, radius_m=.1, final_action=0, logged_pre_m=3.5, logged_post_m=0.)
    return source,r


def sample(items, prior=None):
    src, rows = map(list,zip(*items))
    dec, _ = audit.eligible_decisions(src,rows)
    pairs,_ = audit.match(dec)
    return audit.select(src,rows,pairs,prior or set(),17)


class StageCWindowTests(unittest.TestCase):
    def test_reverse_stratum_census_reused_controls_neither_and_seed_stability(self):
        items=[record("f0",0,"navigate",2),record("f1",0,"navigate",3),record("s",1,"explore",2)]
        for scene in ["c","b","d","e"]:
            items.extend([record(scene+"f",0,"explore",3,scene=scene),
                          record(scene+"s",1,"climb_stair",4,scene=scene)])
        windows,links,design=sample(items,{"f1"})
        self.assertEqual((windows,links,design),sample(items[::-1],{"f1"}))
        self.assertEqual(sum(l["stratum"]=="failure_only_navigate" for l in links),2)
        self.assertEqual(sum(l["stratum"]=="neither_navigate" for l in links),3)
        self.assertEqual(design["reused_window_uids"],{"s":2})
        self.assertEqual(len(windows),len({r["episode_uid"] for r in windows}))
        self.assertEqual(design["previously_reviewed_selected_uids"],["f1"])
        control=next(r for r in windows if r["episode_uid"]=="s")
        self.assertEqual(set(json.loads(control["linked_uids_json"])),{"f0","f1"})

    def test_never_controls_fractional_time_earliest_ties_and_pre_decision_only(self):
        items=[]
        for group,value in enumerate([.1,.5,1.,3.]):
            scene=str(group)
            items.extend([record(scene+"f",0,None,4,minimum=value,scene=scene),
                          record(scene+"s",1,"navigate",5,scene=scene,count=31)])
        windows,links,design=sample(items)
        self.assertEqual((design["failure_windows"],design["success_windows"]),(4,4))
        self.assertEqual({l["stratum"] for l in links},set(audit.BANDS))
        self.assertTrue(all(l["relationship"]=="same_context_fractional_time" for l in links))
        for r in windows:
            self.assertEqual(r["center_step"],2 if r["side"]=="failure" else 4)
            if r["side"]=="failure":
                self.assertEqual(r["tied_pre_minimum_count"],2)
            self.assertIn(r["center_step"],json.loads(r["sample_steps_json"]))
            self.assertEqual(len(set(json.loads(r["sample_steps_json"]))),6)


if __name__ == "__main__":
    unittest.main()
