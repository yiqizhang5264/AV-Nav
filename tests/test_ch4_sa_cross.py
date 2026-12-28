import hashlib
import itertools
import json
from pathlib import Path
import random
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_sa_cross as sa


class FakeSolver:
    """Exercise the replay adapter, not the deployed optimizer, without CuPy."""
    def __init__(self,env,**params):
        self.env=env
        self.env.random.random()

    def reset(self):
        self.r = self.env.random.random()

    def run(self):
        matrix=self.env.dist
        values=[self.env.cp.random.random((400,)) for _ in range(20)]
        flip=(self.r < .5) ^ (values[0][0] < .5)
        route=[0,2,1] if flip else [0,1,2]
        return sa.cost(matrix,route),route


def solver():
    mod=types.SimpleNamespace(random=random.Random(1),cp=sa.Cpu(),SA_ALGORITHM=FakeSolver)
    def env(dist):
        mod.dist=dist
        return mod
    mod.SA_ENV=env
    mod.build_distance_matrix=lambda xy,vals,ignore_rot: np.linalg.norm(xy[:,None]-xy[None,:],axis=2)*(1-vals/vals.max()/2)
    return mod


def make(mod,reverse=False,seed=1,uniform=.25):
    xy=np.array([[0.,0.],[1.,0.],[0.,3.]])
    vals=np.array([0.,3.,2.])
    if reverse:
        xy=xy[[0,2,1]]; vals=vals[[0,2,1]]
    dist=mod.build_distance_matrix(xy,vals,True)
    tape=np.full((20,400),uniform)
    py=np.asarray(random.Random(seed).getstate()[1],dtype=np.uint64)
    path=sa.replay(mod,dist,py,tape)
    return dict(pts=xy,vals=vals,dist=dist,uniforms=tape,py=py,path=np.array(path),
                chosen=xy[path[1]],last=np.zeros(2),goal=np.zeros(2),count=0,stuck=0)


class TestCross(unittest.TestCase):
    def test_exact_against_brute_force(self):
        rng=np.random.default_rng(21)
        for m in [1,2,3,5,7]:
            points=rng.random((m+1,2))
            dist=rng.uniform(0.1,5.,(m+1,m+1))
            o=sa.optimum(dist,points)
            routes=sorted((sa.cost(dist,(0,)+tail),tail) for tail in itertools.permutations(range(1,m+1)))
            first=routes[0][1][0]
            self.assertAlmostEqual(routes[0][0],o['cost'])
            self.assertEqual(o['path'],[0]+list(routes[0][1]))
            if m>1:
                second=min(c for c,t in routes if t[0]!=first)
                self.assertAlmostEqual(second-o['cost'],o['second_first_gap'])
                self.assertAlmostEqual(routes[1][0]-o['cost'],o['second_route_gap'])
            else:
                self.assertIsNone(o['second_first_gap'])
                self.assertIsNone(o['second_route_gap'])
        self.assertEqual(sa.optimum(dist,points,2)['status'],'skipped')

    def test_top_two_and_counters(self):
        xy=np.array([[0.,0.],[1.,1.],[1.,0.],[3.,0.]])
        memory=dict(last=np.array([1.5,0.]),goal=xy[2],count=78,stuck=23)
        self.assertEqual(sa.choose(xy,[0,1,2,3],memory)['xy'],[1.,0.])
        self.assertEqual(sa.choose(xy,[0,1,3,2],memory)['reason'],'below_top2')
        self.assertEqual(sa.choose(xy,[0,1,2,3],dict(memory,count=79))['xy'],[1.,1.])
        self.assertEqual(sa.choose(xy,[0,1,2,3],dict(memory,stuck=24))['reason'],'counter_limit')
        self.assertEqual(sa.choose(xy,[0,1,2,3],dict(memory,last=np.zeros(2)))['reason'],'missing')

    def test_cross_and_restore(self):
        mod=solver()
        state=random.getstate()
        a,b=make(mod),make(mod,True,seed=2,uniform=.75)
        result=sa.compare(dict(A=a,B=b),mod,sensitivity=2)
        self.assertEqual(state,random.getstate())
        self.assertEqual(result['status'],'verified')
        self.assertEqual(len(result['cells']),8)
        self.assertTrue(result['equal']['same_gain_by_xy'])
        self.assertFalse(result['equal']['pts'])
        self.assertTrue(all(result['one_axis_switches'].values()))
        json.dumps(result,allow_nan=False)
        same=sa.compare(dict(A=a,B=a),mod)
        self.assertFalse(any(same['one_axis_switches'].values()))
        b['chosen']=np.zeros(2)
        mismatch=sa.compare(dict(A=a,B=b),mod)
        self.assertEqual(mismatch['status'],'unverified')
        self.assertNotIn('one_axis_switches',mismatch)

    def test_tape_and_missing(self):
        tape=sa.Uniforms(np.zeros((1,2)))
        with self.assertRaises(ValueError):
            tape.random((1,))
        tape.random((2,))
        with self.assertRaises(ValueError):
            tape.random((2,))
        result=sa.analyze(Path('nonexistent_a'),Path('nonexistent_b'),56)
        self.assertEqual(result['status'],'missing')
        self.assertIn('0056.npz',result['error'])

    def test_pinned_source(self):
        raw=b'import cupy as cp\nimport random\n'
        with patch.object(Path,'read_bytes',return_value=raw):
            with self.assertRaises(ValueError):
                sa.load_source(Path('a'))
            with patch.object(sa,'PIN',hashlib.sha256(raw).hexdigest()):
                mod=sa.load_source(Path('a'))
                self.assertIsInstance(mod.random,random.Random)
                self.assertEqual(mod.cp.asnumpy([1]).tolist(),[1])


if __name__=='__main__':
    unittest.main()
