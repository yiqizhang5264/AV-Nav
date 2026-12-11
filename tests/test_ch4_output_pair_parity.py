import unittest

from research.chapter4.output_pair_parity import compare


def sample(jpegs):
    return dict(outcome=dict(identity="scene:1",steps=1,actions=[2],truncated_protocol=True,action_sha256="a",
                             action_mode_sha256="b",metrics={"success":0.0},elapsed_s=2.0),
                trace=dict(reviews=[],records=[dict(elapsed_s=.3,goal="x",frontier_gains=[],rng="t")]),
                configuration={"qwen":"same"},identity={"scene":"A"},jpeg_bytes=jpegs*100,jpeg_count=jpegs)


class OutputParityTests(unittest.TestCase):
    def test_equal_signed_pair_keeps_unreached_treatment_visible(self):
        a=sample(1);b=sample(0);b["trace"]["records"][0]["elapsed_s"]=.05
        result=compare(a,b)
        self.assertTrue(result["accepted"])
        self.assertTrue(result["skipped_review_coverage"])

    def test_same_actions_with_changed_memory_is_not_equivalent(self):
        a=sample(1);b=sample(0)
        b["trace"]["records"][0]["goal"]="other"
        result=compare(a,b)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["first_step_difference"]["goal"]["step_ordinal"],0)

    def test_missing_seed_or_record_or_extra_review_fails(self):
        a=sample(1);b=sample(0)
        del b["trace"]["records"][0]["rng"]
        self.assertFalse(compare(a,b)["accepted"])
        b=sample(0);b["trace"]["records"]=[]
        self.assertFalse(compare(a,b)["gates"]["trace_coverage"])
        b=sample(0);b["trace"]["reviews"].append({"response":True})
        self.assertFalse(compare(a,b)["gates"]["requests_and_responses"])
