import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import ch4_batch_prior as bp


class BatchPriorTest(unittest.TestCase):
    def setUp(self):
        self.meta = dict(uid="test:1", target="tv_monitor", fork=8, score=.4,
                         box_xyxy=[265, 80, 375, 130], privileged="forbidden")
        self.mask = np.zeros((480, 640), bool)
        self.mask[80:130, 265:375] = True
        self.depth = np.full(self.mask.shape, 2.)
        self.ans = dict(length_m=[.45, .6, .9], depth_m=[.02, .07, .17],
                        height_m=[.2, .3, .45], missing_toward="NONE",
                        partial=False, size_confidence=.5)

    def test_six_and_suspended(self):
        for target in ("chair", "sofa", "bed", "tv_monitor", "plant", "toilet"):
            m = bp.measure(dict(self.meta, target=target), self.depth, self.mask)
            g = bp.fuse(m, self.ans)
            self.assertEqual(g["status"], "ok")
            self.assertAlmostEqual(g["front"] @ g["tangent"], 0.)
            self.assertGreater(g["bottom_z_m"], 1.)
            self.assertAlmostEqual(g["size"][2], .3)
            self.assertFalse(g["semantic_front_known"])
            self.assertNotIn("forbidden", bp.prompt(m))

    def test_depth_and_interval_rejection(self):
        d = self.depth.copy()
        d[self.mask] = np.nan
        self.assertEqual(bp.measure(self.meta, d, self.mask)["status"], "insufficient_depth")
        m = bp.measure(self.meta, self.depth, self.mask)
        with self.assertRaises(ValueError):
            bp.fuse(m, dict(self.ans, height_m=[.6,.5,.4]))
        self.assertEqual(bp.fuse(m, dict(self.ans, length_m=[.1,.2,.3]))["status"], "inconsistent_size")

    def test_mock_round(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/"views").mkdir()
            (root/"perception").mkdir()
            (root/"input.json").write_text(json.dumps(self.meta))
            for name in ("current", "history"):
                Image.new("RGB", (640, 480)).save(root/"views"/(name+".png"))
            Image.fromarray(self.mask.astype("uint8")*255).save(root/"perception/mask.png")
            np.savez(root/"views/current.npz", depth=self.depth, labels=self.mask)
            def answer(port, paths, text):
                self.assertEqual([p.name for p in paths], ["history.png", "current.png", "annotation.png"])
                return dict(raw=dict(choices=[dict(finish_reason="stop",
                                                   message=dict(content=json.dumps(self.ans)))]))
            self.assertEqual(bp.process(root, root/"ok", 12, answer), "ok")
            self.assertEqual(bp.process(root, root/"bad", 12, lambda *a: {}), "prior_failed")
            with self.assertRaises(FileExistsError):
                bp.process(root, root/"ok", 12, answer)
            self.assertTrue((root/"bad"/"measurement.json").is_file())
