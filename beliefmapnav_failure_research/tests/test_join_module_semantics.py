import copy
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import join_module_semantics as join


def inputs(root):
    common=dict(episode_uid="f",scene_id="s",target_category="chair",stdout_path="log",
                stdout_start_line="1",stdout_stats_line="21")
    source=dict(common,image_dir=str(root),dataset_row_sha256="row",success="0")
    slot=dict(common,side="failure",original_image_dir=str(root),anchor_kind="closest",center_step="2",
              policy_actions="6",final_action="1",first_window_step="0",last_window_step="5",
              center_distance_m="2",sample_steps_json="[0,1,2,3,4,5]",strata_json='["A"]')
    dist=[4,3,2,2,3,3,3]
    actions=[1]*6
    sha=hashlib.sha256(bytes(actions)).hexdigest()
    r=dict(common,status="aligned",episode_row_sha256="row",actions_sha256=sha,dataset_sha256="data",
           success=0,action_count=6,cached_distance_trace_m=dist,goals_key="goals",radius_m=.1)
    table=root/"test.semantic.txt"
    table.write_text('HM3D Semantic Annotations\n1,ffc,chair,1\n2,fff,wall,1\n',encoding="utf-8")
    trace=dict(episode_uid="f",stdout_path="log",rows=[])
    rec=dict(episode_uid="f",episode_row_sha256="row",actions_sha256=sha,dataset_sha256="data",goals_key="goals",
             semantic_table=str(table),semantic_table_sha256=join.digest(table),target_category="chair",
             camera=dict(width=5,height=4),geometry=dict(aligned=True),
             instance_mapping=dict(aligned=True,goals=[dict(semantic_id=1)]),frames=[])
    for t in range(6):
        im=root/f"{t}.jpg"
        im.write_bytes(bytes([t]))
        positive=t==2
        confirmed=t!=3
        rgb=dict(source=str(im),sha256=join.digest(im),aligned=confirmed,absolute_match_passed=True,
                 wrong_step_indistinguishable=not confirmed,near_duplicate_archived_steps=[],
                 near_duplicate_replay_steps=[],masked_errors={"mae":1,"p95":2},best_wrong_minus_own_mae=8)
        sem=dict(instance_pixels={"1":int(positive)},target_pixels=int(positive),known_instance_pixels=20,
                 total_pixels=20,target_fraction=int(positive)/20) if confirmed else None
        f=dict(step=t,action=1,rgb=rgb,historical_semantics=sem,pre_distance_m=98,
               replay_label_histogram={"1":int(positive),"2":20-int(positive)})
        rec["frames"].append(f)
        events=([dict(event="map_post_true",lf=2*t+1,value=None)] if t in (0,3) else [])
        trace["rows"].append(dict(policy_step=t,action=1,action_line=2*t+2,
             mode="navigate" if t==1 else "explore",distance_m=dist[t],events=events,
             derived_signals=["detected_candidate_print"] if events else []))
    return source,slot,r,trace,rec


class ModuleSemanticTests(unittest.TestCase):
    def test_geodesic_not_render_distance_strict_history_and_three_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=inputs(Path(tmp))
            frames,ep=join.combine(*args,"render")
            anchor=ep["anchor"]
            self.assertEqual((anchor["semantic_presence"],anchor["target_pixels"],anchor["cached_pre_distance_m"]),("present",1,2))
            self.assertFalse(anchor["candidate_marker"])
            self.assertEqual(anchor["history"]["latest_strictly_prior"]["map_post_true"],[0,1])
            self.assertEqual(anchor["history"]["latest_strictly_prior"]["navigate_mode"],[1,4])
            self.assertTrue(frames[3]["positive_post_print"])
            self.assertEqual((frames[3]["semantic_presence"],frames[3]["target_pixels"]),("unknown",None))
            self.assertEqual((frames[0]["semantic_presence"],frames[0]["target_pixels"]),("absent",0))
            self.assertEqual(ep["frame_counts"]["accepted"],5)
            self.assertEqual(ep["frame_counts"]["present_without_candidate_marker"],1)

    def test_changed_hash_goal_histogram_or_action_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            src,slot,r,trace,rec=inputs(Path(tmp))
            for tag in ("histogram","image","actions","trace"):
                with self.subTest(tag=tag):
                    record=copy.deepcopy(rec)
                    steps=copy.deepcopy(trace)
                    if tag=="histogram":
                        record["frames"][2]["replay_label_histogram"]={"1":0,"2":20}
                    elif tag=="image":
                        record["frames"][2]["rgb"]["sha256"]="wrong"
                    elif tag=="actions":
                        record["actions_sha256"]="wrong"
                    else:
                        steps["rows"][4]["distance_m"]=77
                    with self.assertRaises(ValueError):
                        join.combine(src,slot,r,steps,record,"render")

    def test_reused_control_counted_once_and_unrendered_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            src,slot,r,trace,rec=inputs(Path(tmp))
            rows,ep=join.combine(src,slot,r,trace,rec,"render")
            _,miss=join.combine(src,slot,r,trace,dict(error="unavailable"),"render")
            self.assertIsNone(miss["anchor"])
            self.assertEqual(miss["unknown_steps"],list(range(6)))
            eps={"f":ep,"f2":dict(miss,episode_uid="f2"),"s":dict(ep,episode_uid="s",side="success")}
            links=[dict(stratum="A",failure_uid=f,success_uid="s",scene_id="s",target_category="chair")
                   for f in ("f","f2")]
            pairs,cov=join.link_evidence(links,eps,{"f":rows,"f2":[],"s":rows})
            self.assertEqual(len(pairs),2)
            self.assertEqual(cov["A"]["success"]["unique_uids"],1)
            self.assertEqual(cov["A"]["success"]["frames"]["frames"],6)
            self.assertEqual(cov["A"]["failure"]["rendered_uids"],1)


if __name__=="__main__":
    unittest.main()
