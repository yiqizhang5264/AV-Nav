from types import SimpleNamespace
import unittest

import numpy as np

from research.chapter4 import camera_geometry as camera
from research.chapter4.instance_policy import Cue
from research.chapter4.linked_policy import bilateral, cloud, relative_camera, top_observation


class NaturalLinkedTransferTest(unittest.TestCase):
    def test_unreviewed_high_box_and_dino_are_outside_frozen_model(self):
        a,b=(0,.1,.2,.4),(.5,.5,.6,.6)
        c=SimpleNamespace(box_sources={a:[dict(model="YOLOv7",score=.91,raw_xyxy_normalized=a)],
                                       b:[dict(model="GroundingDINO",score=.99,raw_xyxy_normalized=b)]},reviews={})
        self.assertIsNone(top_observation(c))
        c.reviews[a]=Cue.REJECT
        self.assertEqual(top_observation(c),(.91,"no",a))

    def test_result_links_a_measured_pose_only(self):
        plans={"stay":[],"left":[2],"forward":[1],"side_right2_aim":[3,3,3,1,1,2,2,2]}
        self.assertEqual(relative_camera(0.,-.5,0.,plans),"side_right2_aim")
        self.assertEqual(relative_camera(0.,0.,30.,plans),"left")
        self.assertIsNone(relative_camera(0.,-.5,90.,plans))
        self.assertIsNone(relative_camera(2.,0.,0.,plans))

    def test_deployed_camera_to_world_axes_and_repeated_observations(self):
        c=SimpleNamespace(transform=np.eye(4),fx=5.,fy=5.)
        d=np.ones((8,10))
        p=cloud(c,d,np.ones_like(d,dtype=bool))
        np.testing.assert_allclose(p[45],[1.,0.,0.])
        self.assertEqual(bilateral(p,p),(1.,1.))
        self.assertEqual(bilateral(p,None),(0.,0.))

    def test_empty_depth_has_no_projected_target_pixels(self):
        depth=np.full((480,640),np.nan)
        mask=np.zeros(depth.shape,dtype=bool)
        plans=camera.view_plans(depth,mask,True)
        self.assertEqual(len(plans),14)
        self.assertFalse(any(camera.projected_scores(depth,mask,plans).values()))
