import unittest

from research.chapter4.paired_audit import compare


def row(t, action, rgb="a"):
    return dict(t=t, pre=dict(rgb=rgb, depth="d", gps="g", compass="c"), action=action)


class PairedAuditTests(unittest.TestCase):
    def test_future_observations_do_not_invalidate_a_shared_prefix(self):
        a = [row(0,2),row(1,1),row(2,1,"future A")]
        b = [row(0,2),row(1,3),row(2,3,"future B")]
        report = compare(a,b,[],[])
        self.assertEqual((report["common_actions"],report["diverging_actions"]),(1,[1,3]))
        self.assertTrue(report["predecision_inputs_equal"])

    def test_mismatched_answer_on_first_changed_action_is_recorded(self):
        request=dict(t=0, request="same", occurrence=0, seed=17, answer_sha256="yes")
        report=compare([row(0,1)],[row(0,2)],[request],[dict(request,answer_sha256="no")])
        self.assertFalse(report["predecision_inputs_equal"])
        self.assertEqual(report["first_unequal_request_or_response_before_action"],0)

    def test_different_length_can_share_all_available_steps(self):
        report=compare([row(0,1)],[row(0,1),row(1,0)],[],[])
        self.assertFalse(report["all_actions_equal"])
        self.assertEqual(report["common_actions"],1)

    def test_missing_observation_is_rejected(self):
        bad=row(0,1)
        bad["pre"].pop("depth")
        with self.assertRaises(ValueError):
            compare([bad],[row(0,1)],[],[])
