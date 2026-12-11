import unittest
from research.chapter4.view_response import LABELS, PLANS, choices, fit, response


def trial():
    prefix=[{"target_boxes":[{"confidence":.7}]}]
    detection={"confidence":.7,"gt":[{"instance":1,"mask_iou":.6},{"instance":2,"mask_iou":0.}]}
    return {"prefix":prefix,"acquired":True,"frozen_ranks":{"scores":dict.fromkeys(PLANS,10)},
            "branches":{name:{"achieved":True,"detections":[dict(detection)]} for name in PLANS}}


class ViewResponseTests(unittest.TestCase):
    def test_changed_instance_is_not_reconfirmation(self):
        r=trial()
        r["branches"]["forward"]["detections"]=[{"confidence":.93,"gt":[{"instance":2,"mask_iou":.8}]}]
        self.assertEqual(response(r,"forward"),"false_support")
        r["branches"]["forward"]["achieved"]=False
        self.assertEqual(response(r,"forward"),"unresolved")

    def test_scoring_uses_only_source_inputs_and_cost(self):
        r=trial()
        counts=fit([r])
        probabilities,picks=choices(counts,r["prefix"],r["frozen_ranks"]["scores"])
        self.assertEqual("stay",picks["fitted"])
        self.assertEqual("stay",picks["geometry"])
        for dist in probabilities.values():
            self.assertEqual(set(dist),set(LABELS))
            self.assertAlmostEqual(sum(dist.values()),1.)

