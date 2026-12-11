import unittest
from types import SimpleNamespace
import numpy as np

from research.chapter4.voxel_memory import query_slabs


class VoxelMemoryTests(unittest.TestCase):
    def test_order_first_hit_shared_face_and_empty(self):
        grid=np.array([[[0,0,0],[1,1,1]],[[.5,0,0],[1.5,1,1]],[[2,0,0],[3,1,1]]])
        ids=np.array([7,4,12])
        def lookup(state,indices,voxels,points):
            hits=((voxels[:,0,None]<=points)&(points<voxels[:,1,None])).all(axis=2)
            valid=hits.any(axis=0)
            return indices[hits.argmax(axis=0)][valid],valid
        for pts in (np.empty((0,3)),np.array([[.5,0,0],[3,0,0],[2,0,0],[1,0,0],[.4,0,0],[8,0,0]])):
            for lim in (1,6,65):
                actual=query_slabs(lookup,None,ids,grid,pts,lim,SimpleNamespace(cat=np.concatenate))
                expected=lookup(None,ids,grid,pts)
                for got,want in zip(actual,expected):np.testing.assert_array_equal(got,want)
