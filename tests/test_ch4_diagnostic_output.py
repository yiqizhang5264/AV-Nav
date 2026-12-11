from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from research.chapter4.diagnostic_output import CollageSink, compact_info


class DiagnosticOutputTests(unittest.TestCase):
    def test_sink_only_discards_numbered_native_jpeg(self):
        cv=Mock();sink=CollageSink(cv)
        self.assertTrue(sink.imwrite("/run/merge_images/3/481.jpg",None))
        for name in ("VLM/annotated_rgb_1.jpg","merge_images/11/debug.jpg","results/4.jpg","merge_images/3/1.png"):
            sink.imwrite(name,None)
        self.assertEqual(sink.suppressed,1);self.assertEqual(cv.imwrite.call_count,4)
        self.assertIs(sink.resize,cv.resize)

    def test_returns_native_info_and_handles_empty_room_subset(self):
        native=Mock();result={"nav_goal":np.array([1.,2.])};native._get_policy_info.return_value=result
        room=np.empty((0,3),np.int32);categories=np.empty(0,np.int64)
        slam=Mock();slam._camera_positions=[np.zeros(2),np.ones(2)]
        slam.get_uninspected_points.return_value=(np.ones((2,3)),None,None,None,None,room,categories)
        with TemporaryDirectory() as folder:
            policy=SimpleNamespace(_visualize=True,attributes_embeddings=object(),slam=slam,room_embedding=None,
                                   query_probability=[1.],_traj_vis=Mock(),step_num=7,task_num=3,result_path=folder)
            sink=CollageSink(Mock())
            self.assertIs(compact_info(native,policy,None,sink),result)
            self.assertIs(policy.room_coords,room);self.assertIs(policy.room_categories,categories)
            self.assertEqual(policy._traj_vis.draw_trajectory.call_count,2)
            self.assertTrue((Path(folder)/"merge_images/3").is_dir())
            self.assertEqual((policy.step_num,sink.suppressed),(8,1))
            native._get_policy_info.assert_called_once()

    def test_degenerate_voxel_sentinel_matches_native_early_return(self):
        vals=(np.array([0,3]),None,None,None,None,np.empty((0,3)),np.array([0]))
        slam=Mock();slam.get_uninspected_points.return_value=vals
        pol=SimpleNamespace(_visualize=True,attributes_embeddings=0,slam=slam,room_embedding=None,
                            query_probability=[],step_num=0)
        sink=CollageSink(Mock())
        compact_info(Mock(),pol,None,sink)
        self.assertEqual((pol.step_num,sink.suppressed),(0,0))

    def test_visual_disabled_does_not_query_map(self):
        native=Mock()
        pol=SimpleNamespace(_visualize=False)
        self.assertIs(compact_info(native,pol,None,CollageSink(Mock())),native._get_policy_info.return_value)
