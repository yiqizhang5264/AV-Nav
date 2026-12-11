import unittest
import numpy as np

from research.chapter4.instance_decision_value import decide, improvement, source_probability, support_bin, update


class InstanceDecisionStudyTest(unittest.TestCase):
    empty={"source":{},"availability":{},"event":{}}

    def test_expected_view_has_value_only_if_it_can_change_the_action(self):
        yes=np.array([.05,.9,.05])
        no=np.array([.9,.05,.05])
        self.assertAlmostEqual(improvement(.2,.5,no,yes),.07)
        self.assertAlmostEqual(improvement(.01,.5,no,yes),0.)
        self.assertAlmostEqual(improvement(.2,.8,no,no),0.)

    def test_no_new_evidence_preserves_existing_probability(self):
        model=dict(self.empty,source={"all":[10,4],"yes":[2,3]})
        self.assertEqual(update(model,"yes","side_right2_aim",{"informative":False}),
                         source_probability(model,"yes"))
        d=decide(self.empty,"yes",{"stay":0,"forward":1,"side_right2_aim":7},
                 {"stay":5,"forward":3,"side_right2_aim":0})
        self.assertEqual(d["selected"],"stay")

    def test_absent_measurement_differs_from_measured_loss_of_support(self):
        self.assertEqual(support_bin(0,0),"unmeasured")
        self.assertEqual(support_bin(15,0),"none")
        self.assertEqual(support_bin(16,8),"retained")
