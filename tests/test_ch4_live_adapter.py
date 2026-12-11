import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from research.chapter4 import live_adapter as live


class Map:
    pixels_per_meter = 10

    def __init__(self):
        self._navigable_map = np.ones((25,25),dtype=bool)
        self.explored_area = self._navigable_map.copy()

    def _xy_to_px(self, xy):
        return np.rint(10*xy).astype(int)+12


class GeometryTests(unittest.TestCase):
    def test_map_axes_blocked_unknown_and_outside(self):
        obs = Map()
        source, dest = live.Pose(0,0,0),live.Pose(.25,0,0)
        self.assertTrue(live._clear_segment(obs,source,dest))
        obs.explored_area[12,13] = False
        self.assertFalse(live._clear_segment(obs,source,dest))
        self.assertFalse(live._clear_segment(obs,source,live.Pose(3,0,0)))

    def test_free_space_and_occlusion_in_source_pose(self):
        snap = live.RayFrame(np.eye(4),np.full((30,40),2.),(30,40),25,25,1)
        free,behind = snap.relations(np.array([[1.,0.,0.],[2.,0.,0.],[3.,0.,0.],[1.,5.,0.]]))
        self.assertEqual(free.tolist(), [True,False,False,False])
        self.assertEqual(behind.tolist(), [False,False,True,False])

    def test_measured_point_axes_and_bad_depth(self):
        # A box on screen left projects to positive left in the episode frame.
        d = np.full((120,160),.4)
        box = (.1,.35,.3,.65)
        point = live._box_point(box,d,np.eye(4),0,5,100,100)
        self.assertAlmostEqual(point[0],2.)
        self.assertGreater(point[1],0)
        self.assertIsNone(live._box_point(box,np.ones_like(d),np.eye(4),0,5,100,100))

    def test_unstable_native_cluster_rejected(self):
        x = np.tile(np.array([.5,.9,.9,.9,.9]),10)
        cloud = np.stack([x, x*0, x*0],axis=1)
        self.assertIsNone(live._goal_from_native_cloud(cloud,np.zeros(3),cloud[0]))


def fake_modules():
    """Exercise exact deployed call order without Habitat, Torch or model services."""
    class Token(int):
        def to(self,device):
            return self
    actions = SimpleNamespace(MOVE_FORWARD=Token(1),TURN_LEFT=Token(2),TURN_RIGHT=Token(3))

    class Detections:
        def __init__(self,score):
            self.boxes = np.array([[.07,.32,.35,.72]])
            self.logits = np.array([score])
            self.phrases = ["chair"]
        def filter_by_conf(self, threshold):
            keep = self.logits >= threshold
            self.boxes,self.logits = self.boxes[keep],self.logits[keep]

    class Sam:
        def segment_bbox(self,image,bbox):
            return np.ones(image.shape[:2],dtype=bool)

    class Detector:
        def predict(self, image):
            return Detections(self.score)

    class Fallback(Detector):
        pass

    class VQA:
        def detection_refinement(self,image,object):
            return self.answer

    class Cloud:
        use_dbscan = True
        def _get_closest_point(self,cloud,position):
            return cloud[np.argmin(np.linalg.norm(cloud[:,:3]-position,axis=1))]
        def update_map(self,name,depth,mask,tf,*args):
            cloud = np.tile(np.array([.65,.05,0.,1.]),(50,1))
            self._get_closest_point(cloud,tf[:3,3])

    class Base:
        def _reset(self):
            self._num_steps=0
            self.counter=1
            self._cur_floor_index=0
            self._done_initializing=True
            self._pitch_angle=0
            self._climb_stair_over=True
            self.invalied_navigation_goal=[]
            self._target_object="chair"
            self._camera_fov=np.radians(80)
            self.device="cpu"
            self._obstacle_map=Map()
            self._observations_cache={"robot_xy":np.zeros(2),"robot_heading":0.}
            self._mobile_sam=Sam()
            self.openai_client=VQA()
            self._object_map=Cloud()
            self.detector=Detector()
            self.do_review=True
            self.score=.9
            self.native=None
        def _get_target_object_location(self,position):
            return self.native
        def _update_object_map(self,rgb,depth,tf,lo,hi,fx,fy):
            self.detector.score=self.score
            d=self.detector.predict(rgb)
            d.filter_by_conf(.8)
            for box in d.boxes:
                mask=self._mobile_sam.segment_bbox(rgb,(box*[160,120,160,120]).tolist())
                if self.do_review:
                    answer=self.openai_client.detection_refinement(rgb,"chair")
                    if answer != "yes":
                        continue
                self._object_map.update_map("chair",depth,mask,tf,lo,hi,fx,fy)
            return d

    class ITM(Base):
        def _explore(self,obs):
            return Token(99)

    def parse(a):
        if a not in ("yes","no"): raise ValueError("malformed")
        return a

    coverage = {
        "vlfm.policy.base_objectnav_policy":dict(BaseObjectNavPolicy=Base,
                TorchActionIDs_plook=actions,parse_vqa_binary_answer=parse),
        "vlfm.policy.itm_policy":dict(BaseITMPolicy=ITM),
        "vlfm.vlm.detections":dict(ObjectDetections=Detections),
        "vlfm.vlm.yolov7":dict(YOLOv7Client=Detector),
        "vlfm.vlm.grounding_dino":dict(GroundingDINOClient=Fallback),
        "vlfm.vlm.openai_api":dict(OpenAI_API=VQA),
        "vlfm.vlm.sam":dict(MobileSAMClient=Sam),
        "vlfm.mapping.object_point_cloud_map":dict(ObjectPointCloudMap=Cloud),
    }
    result = {}
    for name,fields in coverage.items():
        module = ModuleType(name)
        for key,value in fields.items():
            setattr(module,key,value)
        result[name] = module
    return result, ITM


class AdapterTests(unittest.TestCase):
    def setup_worker(self,arm):
        directory=TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        mods, cls=fake_modules()
        patched=patch.dict(sys.modules,mods)
        patched.start()
        self.addCleanup(patched.stop)
        guard=patch.object(live,"_INSTALLED",None)
        guard.start()
        self.addCleanup(guard.stop)
        path=live.install(arm,Path(directory.name),500)
        p=cls()
        p._reset()
        p.openai_client.answer="yes"
        return p,path

    @staticmethod
    def ingest(p):
        rgb=np.zeros((120,160,3),dtype="uint8")
        return p._update_object_map(rgb,np.full((120,160),.19),np.eye(4),0,5,100,100)

    def test_only_explicit_same_mask_yes_can_handoff(self):
        for answer,requested,expected in [("yes",True,True),("yes",False,False),
                                         ("no",True,False),("?",True,False)]:
            with self.subTest(answer=answer,requested=requested):
                p,path=self.setup_worker("shared")
                p.openai_client.answer=answer
                p.do_review=requested
                result=self.ingest(p)
                self.assertEqual(len(result.logits),1)
                xy=p._get_target_object_location(np.zeros(2))
                self.assertEqual(xy is not None,expected)
                if expected:
                    np.testing.assert_allclose(xy,[.65,.05])
                    p.invalied_navigation_goal=[np.array([.64,.05])]
                    self.assertIsNone(p._get_target_object_location(np.zeros(2)))
                lines=[json.loads(s) for s in path.read_text().splitlines()]
                event=next(x for x in lines if x["event"]=="observations")
                self.assertEqual(event["candidates"][0]["stable_rejected_cloud"],expected)
                self.assertEqual(event["candidates"][0]["detector_returns"][0]["model"],"YOLOv7")

    def test_missing_sensor_depth_cannot_enable_handoff(self):
        p,path=self.setup_worker("shared")
        p._update_object_map(np.zeros((120,160,3),dtype="uint8"),np.ones((120,160)),
                             np.eye(4),0,5,100,100)
        self.assertIsNone(p._get_target_object_location(np.zeros(2)))

    def test_baseline_preserves_action_rng_and_native_target(self):
        p,path=self.setup_worker("baseline")
        before=np.random.get_state()
        self.ingest(p)
        after=np.random.get_state()
        self.assertEqual(before[0],after[0])
        np.testing.assert_equal(before[1],after[1])
        self.assertEqual(before[2:],after[2:])
        self.assertIsNone(p._get_target_object_location(np.zeros(2)))
        self.assertEqual(p._explore({}),99)
        p.native=np.array([4.,5.])
        self.assertIs(p._get_target_object_location(np.zeros(2)),p.native)

    def test_below_threshold_turn_and_mismatch_yield_control(self):
        p,path=self.setup_worker("fixed")
        p.score=.4
        self.assertEqual(len(self.ingest(p).logits),0)
        self.assertIsNone(p._get_target_object_location(np.zeros(2)))
        self.assertEqual(p._explore({}),2)
        p._num_steps+=1
        # Rotation failed in this fixture: the original exploration resumes.
        self.assertEqual(p._explore({}),99)
        logs=[json.loads(s) for s in path.read_text().splitlines()]
        self.assertIn("pose_mismatch",[r.get("reason") for r in logs])

    def test_active_option_and_stairs_priority(self):
        p,path=self.setup_worker("active")
        p.score=.4
        self.ingest(p)
        p._climb_stair_over=False
        self.assertEqual(p._explore({}),99)
        p._climb_stair_over=True
        self.assertIn(p._explore({}),(1,2,3))
        self.assertNotEqual(p._ch4_state.spent,0)

    def test_evidence_single_weak_view_delegates(self):
        p,path=self.setup_worker("evidence")
        p.score=.4
        self.ingest(p)
        self.assertEqual(p._explore({}),99)
        self.assertIsNone(p._get_target_object_location(np.zeros(2)))

    def test_matched_direct_uses_first_weak_localized_view(self):
        p,path=self.setup_worker("direct")
        p.score=.4
        self.ingest(p)
        self.assertIn(p._explore({}),(1,2,3))
        event=next(r for r in map(json.loads,path.read_text().splitlines()) if r["event"]=="option")
        self.assertEqual(event["action"],"approach")
        self.assertEqual(event["source_groups"],1)

    def test_all_single_fork_arms_share_trigger_and_return_to_native_policy(self):
        opportunities = []
        for arm in live.FORK_ARMS:
            p,path = self.setup_worker(arm)
            p.score=.4
            self.ingest(p)
            from research.chapter4.instance_policy import Decision
            with patch.object(live, "select_option", side_effect=lambda inst,opts,b:
                              Decision(next(o for o in opts if o.key=="turn_left"),"fixture",{})):
                action=p._explore({})
                p._num_steps+=1
                self.assertEqual(p._explore({}),99)
                self.assertIsNone(p._get_target_object_location(np.zeros(2)))
            rows=[json.loads(s) for s in path.read_text().splitlines()]
            found=[r for r in rows if r["event"]=="common_opportunity"]
            self.assertEqual(len(found),1)
            opportunities.append(found[0])
            expected={"one_frontier":99,"one_review":found[0]["review_sequence"][0],
                      "one_direct":found[0]["approach_sequence"][0]}
            self.assertEqual(action,expected[arm])
            self.assertEqual(found[0]["approach_sequence"][-1],1)
        self.assertEqual(opportunities[0],opportunities[1])
        self.assertEqual(opportunities[0],opportunities[2])


if __name__ == "__main__":
    unittest.main()
