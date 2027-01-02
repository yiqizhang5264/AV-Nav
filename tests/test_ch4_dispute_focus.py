from pathlib import Path
import io
import sys
import unittest
import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_dispute_focus as study


class TestContext(unittest.TestCase):
    def setUp(self):
        b = io.BytesIO()
        a = np.full((16,20,3), [0,128,255], dtype=np.uint8)
        Image.fromarray(a).save(b,format='PNG')
        self.view = ([1,2,3,4], [4,4,12,12], b.getvalue())

    def test_inside_unchanged_context_scaled_no_resampling(self):
        view = study.focus(self.view)
        self.assertEqual(view[:2],self.view[:2])
        a = np.array(Image.open(io.BytesIO(view[2])))
        self.assertEqual(a.shape,(16,20,3))
        self.assertTrue((a[2:14,2:14] == [0,128,255]).all())
        self.assertEqual(a[1,1].tolist(),[96,128,160])
        self.assertEqual(a[14,14].tolist(),[96,128,160])
        before,after = (study.paired.packet([v,v]) for v in [self.view,view])
        for req in (before,after):
            parts = req['messages'][0]['content']
            del parts[2::2]
        self.assertEqual(before,after)

    def test_boundary_and_invalid_pixels(self):
        p,_,png = self.view
        v = study.focus((p,[0,0,19.9,15.9],png))
        self.assertTrue((np.array(Image.open(io.BytesIO(v[2]))) == [0,128,255]).all())
        with self.assertRaises(ValueError):
            study.focus((p,[1,3,0,9],png))
