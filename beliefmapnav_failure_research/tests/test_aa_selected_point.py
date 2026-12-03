import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import probe_aa_selected_point as p


def cloud_fn(depth,mask,fx,fy):
    v,u=np.where(mask)
    d=depth[v,u]
    return np.stack((d,-(u-depth.shape[1]//2)*d/fx,-(v-depth.shape[0]//2)*d/fy),axis=1)


class SelectedPointTest(unittest.TestCase):
    def test_inverse_and_forward_unique(self):
        mask=np.ones((7,9),bool)
        depth=np.full((7,9),2.,np.float32)
        matrices=[(0,np.eye(4)),(180,np.diag([-1,1,-1,1]))]
        xyz=np.array([2,-.5,.5])
        inv=p.inverse_matches(xyz,matrices,4.,mask)
        fwd=p.forward_matches(xyz,matrices,mask,depth,4.,cloud_fn,
                              lambda m,q:q@m[:3,:3].T+m[:3,3])
        self.assertEqual([(e["u"],e["v"]) for e in inv],[(5,2)])
        labels=np.full_like(depth,7,dtype=int)
        outcome=p.mark_pixel(inv,fwd,depth,depth,labels,mask,0.5,5.,{7:{"category":"toilet"}},{7},{"rgb":True})
        self.assertEqual(outcome["semantic_id"],7)
        self.assertTrue(outcome["legal_instance"])
        invalid=p.mark_pixel(inv,fwd,depth,depth,labels,mask,.5,5.,{7:{"category":"toilet"}},{7},{"rgb":False})
        self.assertIsNone(invalid["semantic_id"])
        bad=p.mark_pixel(inv,[],depth,depth,labels,mask,.5,5.,{7:{"category":"toilet"}},{7},{})
        self.assertIn("no_unique_common_ray_and_depth_pixel",bad["reasons"])

    def test_ambiguous_ray_and_filled_depth(self):
        a=dict(pitch_deg=0,u=1,v=1,ray_forward_m=2.)
        mat=np.ones((2,2)); raw=np.zeros((2,2))
        for rays in ([a,a],[a]):
            o=p.mark_pixel(rays,[a],raw,mat,np.ones((2,2),int),mat,.5,5.,{1:{"category":"x"}},{1},{})
            self.assertIsNone(o["semantic_id"])
        self.assertEqual(p.inverse_matches(np.array([2.,-.6,-.5]),[(0,np.eye(4))],4.,np.ones((7,9),bool)),[])


if __name__=="__main__":
    unittest.main()
