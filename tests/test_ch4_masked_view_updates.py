import unittest
import numpy as np
from research.chapter4.masked_view_updates import source_support, bind, readout, semantic_truth


class MaskedPairsTests(unittest.TestCase):
    def test_geometry_follows_real_surface(self):
        d=np.full((48,64),2.)
        m=np.zeros_like(d,dtype=bool); m[16:26,24:34]=True
        pts=source_support(d,m)
        geom=bind(pts,d,m,[])
        self.assertTrue(geom["associated"])
        self.assertEqual(geom["n_consistent"],100)
        geom=bind(pts,d+1,m,[])
        self.assertFalse(geom["qualified"])
        geom=bind(pts,d,~m,[])
        self.assertTrue(geom["qualified"])
        self.assertFalse(geom["associated"])

    def test_motion_and_repeated_frame_do_not_update(self):
        good=dict(qualified=True,associated=True)
        for achieved,same,key in ((False,False,"incomplete_motion"),(True,True,"same_observation")):
            self.assertEqual(readout(.2,.9,good,achieved,same,1),(key,"pending","pending"))

    def test_corroboration_and_qualified_miss(self):
        self.assertEqual(readout(.7,.81,dict(associated=True,qualified=True),True,False,1),
                         ("associated_score_rise","pending","eligible"))
        self.assertEqual(readout(.81,None,dict(associated=False,qualified=True),True,False,0),
                         ("qualified_miss","eligible","pending"))
        self.assertEqual(readout(.81,None,dict(associated=False,qualified=False),True,False,0),
                         ("unqualified_miss","eligible","eligible"))

    def test_truth_ambiguity_does_not_become_negative(self):
        self.assertEqual(semantic_truth({"gt":[{"instance":43,"mask_iou":.28}]}),
                         ("ambiguous_partial_overlap",None))
        self.assertEqual(semantic_truth({"gt":[{"instance":43,"mask_iou":0}]}),
                         ("no_legal_overlap",None))
        self.assertEqual(semantic_truth(None),("unknown",None))
