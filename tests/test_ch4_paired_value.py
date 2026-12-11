import unittest
from research.chapter4.paired_value import outcome,choose


def hit(iou,instance=1):
    return {"instance":instance,"mask_iou":iou}


def branch(ious,achieved=True):
    return {"achieved":achieved,"detections":[{"confidence":.85,"gt":ious}]}


class PairedValueTests(unittest.TestCase):
    def test_new_legal_target_has_its_own_label(self):
        self.assertEqual(outcome([hit(.51)],branch([hit(.6,2)])),("any_other_or_new_legal",0))
        self.assertEqual(outcome([hit(.51)],branch([hit(.6)])),("same_legal",1))
        self.assertEqual(outcome([hit(0)],branch([hit(.6)])),("any_other_or_new_legal",0))

    def test_collision_and_partial_overlap_remain_separate(self):
        self.assertEqual(outcome([hit(.9)],branch([hit(.8)],False)),("unreached",0))
        self.assertEqual(outcome([hit(.9)],branch([hit(.05)])),("partial_or_ambiguous",0))
        self.assertEqual(outcome([hit(.9)],branch([hit(0)])),("zero_overlap",-1))

    def test_no_observation_outcomes_are_needed_to_choose(self):
        source=[{"target_boxes":[{"confidence":.42}]}]
        geometry={"commands":{"stay":[],"forward":[1],"left":[2]},"hypotheses":[]}
        ref,chosen,_=choose(source,{"stay":4,"forward":3,"left":2},geometry,{})
        self.assertEqual((ref,chosen),("forward","stay"))
