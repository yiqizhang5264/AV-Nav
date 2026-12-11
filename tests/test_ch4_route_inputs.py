import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from research.chapter4.route_inputs import attach


class NativeRouteRecorderTest(unittest.TestCase):
    def test_snapshot_includes_route_order_and_actual_final_subgoal(self):
        class Planner:
            def infer(self,x,g):
                return {"sorted_pts":x[[0,2,1]],"sorted_values":g[[0,2,1]]}
        class Policy:
            _num_steps=17
            _cur_floor_index=2
            _last_frontier=np.array([1.,0.])
            _last_goal=np.array([1.,0.])
            _last_point_num=1
            stuck_count=0
            def _get_max_information_gain(self,obs,frontiers):
                p=Planner().infer(np.array([[0.,0.],*frontiers]),np.array([0,2,1]))
                return p["sorted_pts"][2],p["sorted_values"][2],{}
        with TemporaryDirectory() as tmp:
            file=Path(tmp)/"trace"
            attach(Policy,Planner,file)
            result=Policy()._get_max_information_gain(None,[[1.,0.],[0.,1.]])
            event=json.loads(file.read_text().splitlines()[1])
            self.assertEqual(event["chosen"],result[0].tolist())
            self.assertNotEqual(event["chosen"],event["solver"][0]["returned"][1])
