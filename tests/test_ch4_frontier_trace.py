import importlib.util
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import random
from tempfile import TemporaryDirectory
import unittest

spec=importlib.util.spec_from_file_location("probe",Path(__file__).resolve().parents[1]/'scripts/ch4_frontier_trace.py')
probe=importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)

class TestTrace(unittest.TestCase):
    def test_neutral(self):
        rng=random.getstate()
        ns=np.random.get_state()
        self.addCleanup(random.setstate,rng)
        self.addCleanup(np.random.set_state,ns)
        class Alg:
            env=SimpleNamespace(dist_matrix=np.eye(3))
            def run(self):
                v=mod.cp.random.random((400,))
                return np.min(v),[0,2,1] if random.random()>.5 else [0,1,2]
        class SA:
            sa=Alg()
            def infer(self,pts,vals):
                _,path=self.sa.run()
                return dict(sorted_pts=pts[path],sorted_values=vals[path])
        class Policy:
            _num_steps=10
            _last_frontier=np.zeros(2)
            _last_goal=np.zeros(2)
            _last_point_num=0
            stuck_count=0
            infeasible_frontiers=[]
            def _get_max_information_gain(self,obs,pts):
                a=SA().infer(np.vstack([[0.,0.],pts]),np.array([0.,1.,1.]))
                return a['sorted_pts'][1],1.,{tuple(p):[1,.2,.8,0] for p in pts}
        mod=SimpleNamespace(cp=SimpleNamespace(random=np.random,asnumpy=np.array),SA=SA,SA_ALGORITHM=Alg)
        cp=mod.cp
        def trial():
            random.seed(100)
            np.random.seed(100)
            a=Policy()._get_max_information_gain(None,np.eye(2))
            return tuple(a[0]),random.random(),np.random.random()
        before=trial()
        with TemporaryDirectory() as folder:
            probe.patch(Path(folder),Policy,mod)
            self.assertEqual(before,trial())
            self.assertIs(cp,mod.cp)
            with np.load(Path(folder)/'0010.npz') as f:
                self.assertEqual(f['uniforms'].shape,(1,400))
                np.testing.assert_array_equal(f['chosen'],f['pts'][f['path'][1]])
                self.assertEqual(f['py'].shape,(625,))
