import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

MODULES=Path(__file__).resolve().parents[1]/"research/chapter4"
with patch.object(sys,"path",[str(MODULES),*sys.path]):
    from blind_camera_choices import apply
    from source_pair import digest, save


class BlindCameraTest(unittest.TestCase):
    def test_can_make_all_predictions_without_a_destination_image_or_any_outcomes(self):
        with TemporaryDirectory() as temp:
            d=Path(temp)
            reg=[dict(row_sha256="f1",scene="room",row_index=1,category="bed",fold="fit"),
                 dict(row_sha256="f2",scene="room",row_index=2,category="bed",fold="fit")]
            save(d/"protocol",dict(samples=reg))
            row=dict(reg[0],acquired=True,prefix=[dict(rgb_sha256="image",target_boxes=[dict(confidence=.71)])],
                     geometry=dict(uid="f1",source_rgb="image",commands={"stay":[],"forward":[1]},hypotheses=[]),
                     frozen_ranks=dict(scores={"stay":3,"forward":2}))
            (d/"source").write_text("\n".join(map(json.dumps,[row,dict(reg[1],acquired=False)])))
            save(d/"model",dict(fit_uids=["old"],fit_scenes=["room"],models={"verified_only":{}},
                                code_sha=digest(MODULES/"conditional_value.py")))
            save(d/"reviews",{})
            save(d/"release",dict(model_sha256=digest(d/"model"),source_view_file_sha256=digest(d/"reviews"),
                                  source_protocol_sha256=digest(d/"protocol"),seed=173))
            apply(d/"source",d/"protocol",d/"model",d/"reviews",d/"release",d/"output")
            records=json.loads((d/"output").read_text())["predictions"]["verified_only"]
            self.assertEqual(records[0]["selected"],"stay")
            self.assertFalse(records[1]["acquired"])
