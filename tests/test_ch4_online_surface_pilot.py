import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from research.chapter4 import online_surface_pilot as pilot


class Value:
    def __init__(self, v):
        self.v = np.asarray(v)
        self.shape = self.v.shape

    def item(self):
        return self.v.item()

    def new_full(self, shape, val):
        return Value(np.full(shape, val))

    def fill_(self, value):
        self.v.fill(value)

    def __getitem__(self, idx):
        return Value(self.v[idx])

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.v


def setup_deployment():
    class YOLO:
        seen = True

        def predict(self, image):
            boxes = [np.array([0., 0., 1., 1.])] if self.seen else []
            return SimpleNamespace(boxes=boxes, logits=[.6] * len(boxes), phrases=["chair"] * len(boxes))

    class SAM:
        def segment_bbox(self, rgb, bbox):
            return np.ones(rgb.shape[:2], dtype=bool)

    class Base:
        _num_steps = 0
        _cur_floor_index = 0
        _target_object = "chair"
        _climb_stair_over = _done_initializing = True
        _pitch_angle = 0

        def _reset(self):
            self._yolo = YOLO()
            self._mobile_sam = SAM()
            self._pointnav_policy = SimpleNamespace(pointnav_prev_actions=Value([1]))
            self._observations_cache = {}
            self.yaw = 0

        def _update_object_map(self, rgb, depth, tf, near, far, fx, fy):
            self._yolo.predict(rgb)
            return SimpleNamespace(num_detections=0)

        def _pointnav(self, goal, stop=False):
            return Value([1])

        def act(self):
            return self._explore(None)

        def stair(self):
            return self._explore(None)

    class ITM(Base):
        def _explore(self, obs):
            return self._pointnav((1., 1.), stop=False)

    class Mixin:
        def _cache_observations(self, observations):
            self._observations_cache = dict(robot_heading=math.radians(self.yaw),
                                            robot_xy=[0., 0.], robot_height=0.)

    locations = {
        "vlfm.policy.base_objectnav_policy": ("BaseObjectNavPolicy", Base),
        "vlfm.policy.habitat_policies": ("HabitatMixin", Mixin),
        "vlfm.policy.itm_policy": ("BaseITMPolicy", ITM),
        "vlfm.vlm.sam": ("MobileSAMClient", SAM),
        "vlfm.vlm.yolov7": ("YOLOv7Client", YOLO),
    }
    modules = {}
    for module, (name, cls) in locations.items():
        modules[module] = ModuleType(module)
        setattr(modules[module], name, cls)
    return type("Deployment", (Mixin, ITM), {}), modules


class OnlineSurfacePilotTests(unittest.TestCase):
    def test_voxel_free_raw_depth_and_native_bearing(self):
        raw = np.full((9, 9), .5)
        mask = np.ones_like(raw, dtype=bool)
        transform = np.eye(4)
        xyz, support = pilot.measured_point(raw, mask, transform, .5, 5, 20., 20.)
        self.assertEqual(support, 1.)
        self.assertAlmostEqual(xyz[0], 2.75)
        self.assertIsNone(pilot.measured_point(np.zeros_like(raw), mask, transform, .5, 5, 20., 20.))
        cue = dict(xyz=[0, 2, 1], eye=[0, 0, 1], yaw=0, score=.5, support=1.)
        self.assertEqual(pilot.choose([cue], [0, 0], 0., 3), (3, 3))
        self.assertEqual(pilot.choose([cue], [0, 0], 180., 3), (-3, -3))

    def test_lost_measurement_normal_branch_and_early_reacquisition(self):
        for arm, expected in [("memory_pilot_shadow", 1), ("memory_pilot_latest", 2),
                              ("memory_pilot_spatial", 2)]:
            cls, modules = setup_deployment()
            with self.subTest(arm=arm), TemporaryDirectory() as work, patch.dict("sys.modules", modules):
                path = pilot.install(arm, Path(work), 500)
                p = cls()
                p._reset()
                rgb = np.zeros((24, 32, 3), dtype=np.uint8)
                raw = np.full((24, 32), .5)
                def observe(t, seen, yaw):
                    p._observations_cache = {}
                    p._num_steps = t
                    p._yolo.seen = seen
                    p.yaw = yaw
                    p._cache_observations({"depth": Value(raw[None, :, :, None])})
                    p._update_object_map(rgb, raw, np.eye(4), .5, 5., 20., 20.)

                observe(0, True, 0)
                self.assertEqual(p.act().item(), 1)
                observe(1, False, -60)
                self.assertEqual(p.stair().item(), 1)
                self.assertEqual(p.act().item(), expected)
                self.assertEqual(p._pointnav_policy.pointnav_prev_actions.item(), expected)
                observe(2, True, -30)
                self.assertEqual(p.act().item(), 1)
                observe(3, False, -60)
                self.assertEqual(p.act().item(), 1)
                events = [json.loads(x) for x in path.read_text().splitlines()]
                triggered = [q for q in events if q.get("triggered")]
                self.assertEqual([(q["t"], q["executed"]) for q in triggered], [(1, expected)])
                self.assertTrue(any(q.get("reason") == "new_box" for q in events))
