import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research/chapter4"))
from depth_dtype_replay import update_memory, measure


class TestPairedDepthReplay(unittest.TestCase):
    def test_each_scale_updates_only_for_strict_improvement(self):
        mem={}
        xyz=[[1,2,3]]
        args=lambda a:np.asarray(a)
        update_memory(mem,args(xyz),args([[4,1,2]]),args([[0,2,5]]),args([.25]))
        info,_=update_memory(mem,args(xyz),args([[7,8,9]]),args([[1,2,3]]),args([.7]))
        self.assertEqual(info["revisits_quality_wins"],[1,0,0])
        self.assertEqual(mem[(1,2,3)][0].tolist(),[7,1,2])
        self.assertAlmostEqual(mem[(1,2,3)][2],.7)

    def test_native_room_tie_uses_first_layer(self):
        vecs=np.eye(3)
        mem={(0,0,0):(np.array([2,1,0]),np.ones(3),0.),(1,0,0):(np.array([0,1,1]),np.ones(3),0.)}
        pr={"attributes":[["x"]]*4,"probability":[[1]]*4}
        out=measure(mem,vecs,["x"],np.array([[1.,0,0]]),pr,vecs)
        self.assertEqual(out[-1].tolist(),[2,1])

    def test_visibility_rays_exclude_far_and_observed_cells(self):
        from depth_station import unknown_count
        mask=np.array([[True]])
        K=np.eye(3)
        E=np.eye(4)
        empty=np.empty((0,3),dtype=int)
        self.assertEqual(unknown_count(mask,K,E,empty),14)
        self.assertEqual(unknown_count(mask,K,E,np.array([[0,0,0],[0,0,14]])),13)

