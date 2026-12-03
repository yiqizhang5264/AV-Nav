import hashlib
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import probe_aa_source_instances as probe


class SourceInstanceTests(unittest.TestCase):
    def test_release_only_identical_rgb_and_valid_identity(self):
        rgb=np.zeros((2,3,3),dtype=np.uint8)
        digest=hashlib.sha256(rgb.tobytes()).hexdigest()
        labels=np.array([[5,8,5],[7,0,-1]],dtype=np.int32)
        mask=np.array([[1,1,0],[0,1,0]],dtype=bool)
        release=probe.measure(mask,labels,rgb,digest,{5,7},{5,7,8},{"identity":True})["overlap"]
        self.assertEqual([release[k] for k in ("mask_pixels","legal_instance_pixels","other_known_pixels","unmapped_or_background_pixels")],
                         [3,1,1,1])
        self.assertEqual(release["by_instance"][0]["iou"],1/4)
        rgb[0,0,0]=1
        rejected=probe.measure(mask,labels,rgb,digest,{5,7},{5,7,8},{"identity":True})
        self.assertEqual(rejected["reasons"],["source_rgb_sha_mismatch"])
        self.assertIsNone(rejected["overlap"])
        rgb[0,0,0]=0
        for invalid in ({"identity":False},{"pose":False},{"endpoint":False}):
            self.assertIsNone(probe.measure(mask,labels,rgb,digest,{5},{5},invalid)["overlap"])
        self.assertIsNone(probe.measure(mask,np.zeros_like(labels),rgb,digest,{5},{5},{})["overlap"])

    def test_sparse_source_frames_and_omissions(self):
        def source(i,t,usable=True):
            return dict(source_id=i,step=t,snapshot_verified=usable,view=dict(camera=0,rgb_sha256="rgb"))
        cases={1:source(1,0),2:source(2,0),3:source(3,4,False),4:source(4,5),5:source(5,8)}
        cancel=[dict(step=20,source_ids=[5]),dict(step=15,source_ids=[1,2,3,4]),dict(step=24,source_ids=[1])]
        groups,omitted=probe.choose_sources(cancel,cases,2)
        self.assertEqual(list(groups),[0,5])
        self.assertEqual(groups[0][0]["withdrawal_steps"],[15,24])
        self.assertEqual([(r["source_id"],r["reason"]) for r in omitted],[(3,"missing_verified_mask_or_source_rgb"),(5,"frame_budget")])
        self.assertEqual(probe.choose_sources([],cases,4),({},[]))

    def test_world_to_policy_gps(self):
        ep=dict(start_rotation=[0,0,0,1],start_position=[1,2,3])
        np.testing.assert_allclose(probe.policy_pose(ep,[3,2.4,0]),[3,-2,.4],atol=1e-7)
        ep["start_rotation"]=[0,2**-.5,0,2**-.5]
        np.testing.assert_allclose(probe.policy_pose(ep,[3,2.4,0]),[-2,-3,.4],atol=1e-7)


if __name__=="__main__":
    unittest.main()
