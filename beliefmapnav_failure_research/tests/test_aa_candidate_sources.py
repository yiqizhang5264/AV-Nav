import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
import zlib

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import aa_observer as aa
from audit_aa_candidate_sources import analyse


class SourceReaderTests(unittest.TestCase):
    def test_link_to_snapshot_and_mismatched_historical_prefix(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            path=p/"trace.jsonl"
            rec=aa.Recorder(path,"q:1")
            st=SimpleNamespace(_num_steps=0,mode="navigate",navigation_steps=20,_try_to_navigate_step=18,
                _cur_floor_index=0,_object_map=SimpleNamespace(clouds={}),_observations_cache={"robot_height":0.0})
            cloud=st._object_map
            light=SimpleNamespace(phrases=["toilet"],logits=[.9])
            xy=np.array([1.,2.])
            mask=np.ones((2,3),dtype=np.uint8)
            rec.call("begin",st,{})
            rec.call("filtered",st,dict(tf_camera_to_episodic=np.eye(4),detections=light))
            rec.call("mask",st,dict(idx=0,detections=light,object_mask=mask,bbox_denorm=[0,0,3,2],rgb=np.zeros((2,3,3),dtype=np.uint8)))
            cloud.clouds["toilet"]=np.array([[1.,2.,3.,1.]])
            rec.call("append",cloud,dict(global_cloud=cloud.clouds["toilet"],object_name="toilet"))
            cloud.last_target_coord=xy
            rec.call("new_best",cloud,dict(target_class="toilet",closest_point_2d=xy))
            rec.call("lookup",st,dict(goal=xy))
            rec.call("action",st,dict(robot_xy=xy,goal=xy,action_numpy=2))
            st._num_steps+=1
            rec.call("begin",st,{})
            rec.call("reuse_near",cloud,dict(closest_point_2d=xy))
            rec.call("lookup",st,dict(goal=xy))
            st.navigation_steps+=1
            rec.call("near_limit",st,dict(g=xy))
            cloud.clouds={}
            rec.call("reset_done",st,{})
            st.mode="explore"
            rec.call("action",st,dict(robot_xy=xy,goal=None,action_numpy=3))
            rec.stream.close()
            stdout=p/"log"
            stdout.write_text("Step: 0 | Mode: navigate | Action: 2\nStep: 1 | Mode: explore | Action: 3\n",encoding="utf-8")
            hist=p/"history.jsonl.gz"
            with gzip.open(hist,"wt",encoding="utf-8") as f:
                f.write(json.dumps(dict(episode_uid="q:1",rows=[dict(policy_step=0,mode="navigate",action=1,events=[],distance_m=2,action_line=3),
                    dict(policy_step=1,mode="explore",action=3,events=[dict(event="goal_invalidation",lf=4)],distance_m=2,action_line=5)])))
            windows=p/"windows.jsonl"
            windows.write_text(json.dumps(dict(episode_uid="q:1",actions_sha256=hashlib.sha256(bytes([1,3])).hexdigest(),
                frames=[dict(step=1,historical_semantics=dict(target_pixels=2,total_pixels=6,instance_pixels={"5":2}))])),encoding="utf-8")
            s,sources,selected=analyse(path,stdout,hist,[windows])
            c=s["L_withdrawals"][0]
            self.assertEqual((s["initial_equal_action_count"],c["step"],c["source_ages_steps"],c["live_rows_at_reset"]),(0,1,[1],{1:1}))
            self.assertFalse(c["action_prefix_equal_before_event"])
            self.assertIsNone(c["physical_instance_id"])
            self.assertEqual(sources[1]["resets"][0]["reason"],"near_limit")
            self.assertTrue(c["verified_source_masks"])
            self.assertEqual(len(selected),2)
            snapshot=next(rec.mask_dir.iterdir())
            snapshot.write_bytes(b"damaged")
            with self.assertRaises(zlib.error):
                analyse(path,stdout,hist,[windows])


if __name__=="__main__":
    unittest.main()
