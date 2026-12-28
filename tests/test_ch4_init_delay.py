import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import ch4_init_delay as delay


class Policy:
    _done_initializing = False
    _initialize_step = 0
    _target_object = 'bed'
    _cur_floor_index = 0
    _camera_height = .88
    _pitch_angle = 0
    _fx = 320.
    _coco_threshold = .8
    _climb_stair_over = True
    mode = 'initialize'


class InitDelayTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        (root/'identity.json').write_text(json.dumps(dict(scene='dummy', row_index=0)))
        with patch.dict(os.environ, OPENAI_BASE_URL='http://localhost:8080', BELIEFMAPNAV_LLM_MODEL='mock'):
            self.c = delay.Controller(root)
        self.addCleanup(self.c.close)
        self.p = p = Policy()
        p._obstacle_map = SimpleNamespace(_look_for_downstair_flag=False)
        p._object_map = SimpleNamespace(has_object=lambda target: False)
        p._observations_cache = dict(robot_xy=np.zeros(2), robot_heading=0., robot_height=0.,
                                     value_map_rgbd=[(None, None, None, np.eye(4))])
        mask = np.zeros((480, 640), dtype=bool)
        mask[100:165, :70] = True
        p._mobile_sam = SimpleNamespace(segment_bbox=lambda *args: mask)
        self.c.raw_depth = np.full(mask.shape, 2., dtype=np.float32)
        self.rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        tensor = Mock()
        tensor.detach.return_value.cpu.return_value.numpy.return_value = self.rgb
        self.obs = dict(rgb=[tensor])

    def step(self, detected):
        self.p._num_steps = self.c.t+1
        self.c.raw = [dict(box=[0, 100, 70, 165], score=.4)] if detected else []
        self.c.yolo_frame = (self.c.t+1, self.rgb.copy(), self.c.raw)
        return self.c.step(self.p, self.obs)

    def events(self, name):
        return [e for e in map(json.loads, (self.c.dst/'events.jsonl').read_text().splitlines())
                if e['event'] == name]

    def test_no_takeover_or_spent_attempts_and_no_stale_trigger(self):
        for t in range(12):
            self.p._initialize_step = t
            self.assertIsNone(self.step(t == 3))
        for key in ('review_yolo', 'obs', 'init_delay_hold'):
            self.assertEqual([e['t'] for e in self.events(key)], list(range(12)))
        self.assertTrue(all(e['ran'] for e in self.events('review_yolo')))
        self.assertEqual(self.events('init_delay_hold')[3]['retained'], 1)
        self.assertEqual(self.c.signal.bank[0][:2], (3, 0))
        self.assertEqual((self.c.signal.tried, self.c.signal.turns), ([], []))
        self.assertEqual(self.c.planned_rounds, 0)
        self.p._initialize_step = 12
        self.p._done_initializing = True
        self.assertIsNone(self.step(False))
        self.assertEqual(self.events('init_delay_release')[0]['bank_size'], 1)
        self.assertEqual(self.events('override') + self.events('trigger'), [])

    def test_native_flag_not_time_and_later_floor_unmodified(self):
        self.p.mode = 'explore'
        self.c.t = 28
        with patch.object(delay.naming.Controller, 'decide', return_value=None) as regular:
            self.assertIsNone(self.step(True))
            regular.assert_not_called()
            self.p._done_initializing = True
            self.assertIsNone(self.step(False))
            self.p._done_initializing = False
            self.p._cur_floor_index = 1
            self.p._obstacle_map = SimpleNamespace(_look_for_downstair_flag=False)
            self.assertIsNone(self.step(False))
            self.assertEqual(regular.call_count, 2)
        self.assertEqual(len(self.events('init_delay_release')), 1)
        self.assertEqual(len(self.events('init_delay_hold')), 1)
        self.assertFalse(self.c.signal.bank)

    def test_missing_depth_is_not_stored_and_release_uses_live_detections(self):
        self.c.raw_depth.fill(0.)
        self.assertIsNone(self.step(True))
        self.assertFalse(self.c.signal.bank)
        self.p._done_initializing = True
        with patch.object(self.c.signal, 'propose', return_value=(None, None, {'status':'no_edge'})) as propose:
            self.assertIsNone(self.step(True))
            self.assertIs(propose.call_args.args[2], self.c.raw)
            self.assertEqual(propose.call_args.args[3], self.c.t)

    def test_native_approach_wins_on_release(self):
        self.assertIsNone(self.step(True))
        self.p._done_initializing = True
        self.p._object_map = SimpleNamespace(has_object=lambda target: True,
                                              get_best_object=lambda target, xy: np.array([1.,0.]))
        self.p.invalied_navigation_goal = []
        self.p._last_object_goal = None
        with patch.object(self.c.signal, 'propose') as propose:
            self.assertIsNone(self.step(True))
            propose.assert_not_called()
        self.assertTrue(self.events('init_delay_release')[0]['native_cloud'])
        self.assertEqual(self.events('native_guard')[0]['reason'], 'approach')
