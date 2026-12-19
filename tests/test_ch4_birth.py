from pathlib import Path
import io
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from ch4_birth import Core, emit, read_array


class TestLiveTransport(unittest.TestCase):
    def test_preserve_masks_and_order(self):
        buf = io.BytesIO()
        arrays = [np.arange(100*300*3,dtype=np.uint8).reshape(100,300,3)[:,:,::-1],
                  np.eye(67,dtype=bool)[None], np.empty(0,bool)]
        for a in arrays:
            emit(buf,a)
        buf.seek(0)
        for a in arrays:
            b = read_array(buf)
            self.assertEqual(b.dtype,a.dtype)
            np.testing.assert_array_equal(b,a)

    def test_truncated_frame(self):
        with self.assertRaises(EOFError):
            read_array(io.BytesIO((4).to_bytes(8,'big')+b'xx'))

    def test_untouched_grid(self):
        class Original:
            def HashMap(self,count,**kw):
                return count,kw
        c = Core(Original(),1000000)
        self.assertEqual(c.HashMap(50000000,shape=3),(1000000,{'shape':3}))
        with self.assertRaises(ValueError):
            c.HashMap(50000)
