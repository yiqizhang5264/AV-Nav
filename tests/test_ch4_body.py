import unittest,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from ch4_body_clearance import swept_hits

class SweptTest(unittest.TestCase):
    def test_foot_roof_and_below(self):
        xyz=np.array([[0,0,0],[0,0,-.04],[0,0,.881],[.19,0,.4],[0,0,.88],[0,0,.34]])
        r=swept_hits(xyz,[0,0],[0,0],0,.18,.88)
        self.assertEqual(r['n'],2)
        self.assertEqual(r['height_m'],[.34,.88])
    def test_shoulder_glance(self):
        xyz=np.array([[.125,.16,.4]])
        for x in [0,.25]:
            self.assertEqual(swept_hits(xyz,[x,0],[x,0],0,.18,.88)['n'],0)
        self.assertEqual(swept_hits(xyz,[0,0],[.25,0],0,.18,.88)['n'],1)
    def test_unknown(self):
        self.assertEqual(swept_hits(np.empty((0,3)),[0,0],[1,1],0,.18,.88)['status'],'unresolved')
    def test_floor_alignment_translation(self):
        xyz=np.array([[.1,.1,3.1],[.1,.1,2.91]])
        self.assertEqual(swept_hits(xyz,[0,0],[0,0],3,.18,.88)['n'],1)
