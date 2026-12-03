import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from summarize_aa_wave import source_summary


class SummarizeWaveTests(unittest.TestCase):
    def setUp(self):
        self.arm=Path("L").resolve()
        self.audit=dict(uid="u",L_withdrawals=[dict(step=7,reason="near_limit",source_ids=[2])],
                        distinct_masks=1,mask_snapshots_verified=1,initial_equal_action_count=6)
        self.sources=[dict(source_id=2,step=3,mask_pixels=4,mask=dict(binary_sha256="m"),
                           view=dict(floor=1),writes=[dict(rows=9)])]
        self.sem=dict(uid="u",arm_directory=str(self.arm),source_trace_sha256="t",actual_L_action_sha256="a",
                      withdrawal_count=1,omitted=[],results=[])

    def extract(self,sem):
        return source_summary(self.audit,self.sources,sem,self.arm,"t","a")

    def test_missing_and_budgeted_masks_remain_unknown(self):
        mask=self.extract(None)["withdrawn_sources"][0]
        self.assertEqual(mask["semantic"]["reasons"],["semantic_result_not_supplied"])
        self.sem["omitted"]=[dict(step=3,source_id=2,reason="frame_budget")]
        result=self.extract(self.sem)
        self.assertEqual(result["mask_measurement_counts"],{"unknown":1})
        self.assertEqual(result["withdrawal_counts_by_branch"],{"near_limit":1})

    def test_measured_zero_cannot_be_confused_with_missing(self):
        row=dict(step=3,source_id=2,withdrawal_steps=[7],mask_sha256="m",reasons=[],overlap=dict(
            mask_pixels=4,legal_instance_pixels=0,legal_fraction_of_mask=0.0,by_instance=[dict(id=21,mask_intersection=0)]))
        self.sem["results"]=[row]
        self.assertEqual(self.extract(self.sem)["withdrawn_sources"][0]["semantic"]["status"],"measured")
        row["withdrawal_steps"]=[8]
        with self.assertRaises(ValueError):
            self.extract(self.sem)


if __name__=="__main__":
    unittest.main()
