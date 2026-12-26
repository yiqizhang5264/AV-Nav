from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from ch4_live92_metrics import review_calls
from ch4_guard92 import Lane, PORTS, GPUS, live


class TestPairedGuard(unittest.TestCase):
    def call(self, k):
        return [dict(t=33, event=e, marker=k) for e in
                ['review_request','association','semantic_request','semantic_response','review']]

    def test_two_reviews_without_motion(self):
        rows = list(review_calls(self.call(38) + self.call(39)))
        self.assertEqual([[e['marker'] for e in row] for row in rows], [[38]*5, [39]*5])

    def test_missing_reply_or_missing_link(self):
        for index in [0, 1, 2, 3]:
            events = self.call(38)
            del events[index]
            with self.assertRaises(ValueError):
                list(review_calls(events + self.call(39)))

    def test_no_verdict_and_rejected_geometry(self):
        events = self.call(1)[:2] + self.call(2)[:4] + self.call(3)
        rows = list(review_calls(events))
        self.assertEqual(len(rows), 2)
        self.assertIsNone(rows[0][-1])
        self.assertEqual(rows[1][-1]['marker'], 3)

    def test_isolated_lanes(self):
        self.assertEqual(GPUS, (0, 3))
        for gpu in GPUS:
            lane = Lane(Path('temp'), gpu)
            self.assertEqual(lane.gpu, gpu)
            self.assertEqual(lane.env['CH4_OA_GPU'], str(gpu))
            self.assertEqual(lane.env['CUDA_VISIBLE_DEVICES'], str(gpu))
            self.assertLess(PORTS[gpu]+999, 15000)
        self.assertGreaterEqual(PORTS[3]-PORTS[0], 1000)
