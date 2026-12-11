import unittest
import numpy as np
from PIL import Image
from research.chapter4.voxel_context_source import patch_grid,read_voxel_slots
from research.chapter4.voxel_context_eval import heldout_predictions


class TestVoxelReadout(unittest.TestCase):
    def test_grid_mass_is_conserved_at_boundaries(self):
        mask=np.zeros((48,64),dtype=bool)
        mask[23:25,31:33]=True
        im=Image.fromarray(np.zeros((48,64,3),dtype=np.uint8))
        images,masses=patch_grid(im,mask)
        self.assertEqual(len(images),22)
        self.assertEqual(images[-1].size,(2,2))
        self.assertTrue(np.allclose(masses[1],[.25]*4))
        self.assertTrue(all(np.isclose(x.sum(),1) for x in masses))

    def test_no_scene_can_train_its_own_predictions(self):
        x=np.arange(12,dtype=float)[:,None]
        cat=np.ones((12,1))
        groups=np.repeat([1,2,3],4)
        y=np.array([0,1,1,0]*3)
        pred=heldout_predictions(x,cat,y,groups)
        y[groups==3]=1-y[groups==3]
        changed=heldout_predictions(x,cat,y,groups)
        np.testing.assert_array_equal(pred[groups==3],changed[groups==3])

    def test_passive_state_reports_null_and_never_aliases_native_tensor(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch unavailable")
        from types import SimpleNamespace
        state=SimpleNamespace(emb_keys=torch.tensor([[1,0,2]]),embedding_book=torch.arange(12).reshape(3,4))
        out=read_voxel_slots(state,[0])
        self.assertEqual(out["valid"].tolist(),[[True,False,True]])
        out["vectors"].zero_()
        self.assertEqual(state.embedding_book[2,0].item(),8)
        with self.assertRaises(ValueError):
            read_voxel_slots(state,[2])
