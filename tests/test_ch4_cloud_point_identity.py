import unittest

import numpy as np

from research.chapter4.cloud_point_identity import positions, probe


class PointIdentityTests(unittest.TestCase):
    def setUp(self):
        self.depth = np.full((9, 9), 1.5)
        self.mesh = self.depth.copy()
        self.labels = np.full((9, 9), 12)
        self.args = dict(source_instance=12, legal={12, 15}, names={12:"tv",15:"TV",128:"tv monitor",8:"table"},
                         aliases={"tv monitor","tv"}, pose_calibrated=True, scene_calibrated=True)
        self.goal = dict(camera_uv=[4.1,4.2], camera_z_m=1.5)

    def get(self, **extra):
        return probe(self.goal,self.depth,self.mesh,self.labels, **dict(self.args, **extra))

    def test_classes(self):
        for value, want in ((12,"same_legal"),(15,"other_legal"),(128,"same_named_nonlegal"),(8,"other_named_surface")):
            self.labels.fill(value)
            self.assertEqual(self.get()["point_identity"], want)
        self.labels.fill(15)
        self.assertEqual(self.get(source_instance=None)["point_identity"], "legal_source_unresolved")

    def test_occluded_sky_and_uncontrolled(self):
        self.goal["camera_z_m"]=3
        self.assertEqual(self.get()["reason"], "point_behind_visible_surface")
        self.goal["camera_z_m"]=1
        self.assertEqual(self.get()["reason"], "point_in_front_of_visible_surface")
        self.goal["camera_z_m"]=1.5
        self.assertEqual(self.get(scene_calibrated=None)["point_identity"],"unknown")
        self.mesh[4,4]=np.inf
        self.assertEqual(self.get()["reason"], "no_comparable_surface_depth")

    def test_boundary_projection_and_missing_depth(self):
        self.labels[3,3]=8
        self.assertEqual(self.get()["reason"],"semantic_boundary")
        self.goal.pop("camera_z_m")
        self.assertEqual(self.get()["reason"], "missing_point_depth")
        self.goal["camera_uv"]=[8.1, 4.]
        self.assertEqual(self.get()["reason"], "out_of_view")

    def test_both_branches_and_missing_points(self):
        self.assertEqual(list(positions({"trials":[{"seed":0,"native":{"goal":self.goal}}]})),
                         [(0,"native",self.goal),(0,"without_near_gate",None)])
