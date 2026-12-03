from collections import OrderedDict
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_goal_surface_texture import Surface, summarize_hits, world_xz


class SurfaceTests(unittest.TestCase):
    def patch_surface(self):
        surf = Surface.__new__(Surface)
        vertices = np.array([[-1,-1,1],[1,-1,1],[0,1,1]],dtype=np.float32)
        arrays = [vertices, np.array([[0],[1],[2]]),np.array([[0,0],[1,0],[.5,1]])]
        surf.accessor = arrays.__getitem__
        surf.primitives = [(0,1,2,0,vertices.min(axis=0),vertices.max(axis=0))]
        image = np.zeros((8,8,3),dtype=np.uint8)
        image[:] = [0x5e,0xb8,0x5c]
        surf.images = OrderedDict({0:image})
        surf.labels = {"5CB85E":(219,"toilet"),"FF0000":(123,"wall")}
        return surf

    def test_world_from_episodic_xy(self):
        ep = {"start_position":[3,4,5],"start_rotation":[0,0,0,1]}
        np.testing.assert_allclose(world_xz(ep,[2,0]),[3,3])
        ep["start_rotation"] = [0,math.sqrt(.5),0,math.sqrt(.5)]
        np.testing.assert_allclose(world_xz(ep,[2,0]),[1,5])

    def test_hit_depth_and_texture_controls(self):
        s = self.patch_surface()
        camera = [0,0,0]
        self.assertEqual(s.query(camera,[0,1,0])["assigned_id"],219)
        self.assertIsNone(s.query(camera,[0,.95,0])["assigned_id"])
        self.assertEqual(s.query(camera,[0,1.05,0])["reason"],"first_surface_outside_1cm_depth_tolerance")
        s.images[0][4,4] = [0,0,255]
        self.assertEqual(s.query(camera,[0,1,0])["reason"],"mixed_or_unmapped_texture_in_nearest_surface_neighbourhood")

    def test_unknown_does_not_become_a_wrong_instance(self):
        x={"relative_to_first_eligible":"after","protocol_stop_legal":True,"labels":["spatial_hit"],
           "result":{"assigned_id":None,"reason":"mixed_or_unmapped_texture_in_nearest_surface_neighbourhood"}}
        y=dict(x,result={"assigned_id":219})
        r=summarize_hits([x,y,dict(y,labels=["terminal"])],{"219"})
        self.assertEqual(r["events"],2)
        self.assertEqual({v["assigned_id"]:v["confirmed_goal"] for v in r["event_counts"]},{"219":True,"unknown":None})


if __name__=="__main__":
    unittest.main()
