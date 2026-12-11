import unittest

from research.chapter4.conditional_value import design, fit_table, select


class ConditionalCameraValueTest(unittest.TestCase):
    geom = {"commands": {"stay": [], "forward": [1], "right": [3]}, "hypotheses": []}
    projection = {"stay": 4, "forward": 3, "right": 1}

    def source(self, strength, answer):
        return design([{"target_boxes": [{"confidence": strength}]}], self.projection,
                      self.geom, answer, "verified_and_source_verdict")

    def test_cannot_consume_retroactive_weak_box_verifier(self):
        with self.assertRaises(ValueError):
            self.source(.78, "yes")
        with self.assertRaises(ValueError):
            self.source(.81, None)
        ref, features = self.source(.85, "no")
        self.assertEqual(ref, "stay")
        self.assertIn("/no", features["right"][0][1])
        self.assertNotIn("/no", features["right"][0][0])
        self.assertEqual(select(dict(reference=ref, features=features), {})[0], ref)

    def test_crossfit_excludes_the_entire_scene(self):
        ref, features = self.source(.5, None)
        data = {s: dict(acquired=True, scene=s, reference=ref, features=features) for s in ("a","b")}
        endpoints = {"a": dict(labels={k: dict(raw_value=int(k == "right")) for k in features}),
                     "b": dict(labels={k: dict(raw_value=-int(k == "right")) for k in features})}
        scenes, stats = fit_table(data, endpoints, exclude="a")
        self.assertEqual(scenes, ["b"])
        self.assertEqual(stats[features["right"][0][1]], {"b": [-1., 1]})
