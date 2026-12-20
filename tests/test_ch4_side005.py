"""Boundary and queue tests for the pinned per-side depth check."""
import ast
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
import numpy as np

SRC=Path(__file__).resolve().parents[1]/"scripts"
sys.path.insert(0,str(SRC))
from ch4_continue_side import pending


def gate():
    # Evaluate the deployed functions without importing Habitat or detector clients.
    path=SRC/"ch4_sector_live.py"
    tree=ast.parse(path.read_text(encoding="utf8"))
    tree.body=[n for n in tree.body if getattr(n,"name",None) in ("visible","check_shot")
               or isinstance(n,ast.Assign) and getattr(n.targets[0],"id",None)=="SIDE_UNKNOWN_FRACTION"]
    scope=dict(np=np,local=SimpleNamespace(BODY_H=.88))
    exec(compile(tree,str(path),"exec"),scope)
    return scope["check_shot"]


class TestSideGate(unittest.TestCase):
    def test_independent_limits(self):
        check=gate()
        points=np.array([[0.,0.,2.]])
        for l,r,hit,expected in [(0,0,False,True),(42,0,False,True),(76,76,False,True),
                    (77,0,False,False),(0,77,False,False),(0,570,False,False),(1,0,True,False)]:
            with self.subTest(left=l,right=r,near=hit):
                d=np.full((480,640),2.)
                d[:,:32].flat[:l]=0.
                d[:,608:].flat[:r]=0.
                if hit:d[100,2]=.60
                v=check((np.zeros(3),np.eye(3),d),points,388.)
                self.assertEqual([s["unknown"]for s in v["sides"]],[l,r])
                self.assertEqual(v["valid"],expected)
        self.assertFalse(check((np.zeros(3),np.eye(3),np.full((480,640),2.)),points*2,388.)["valid"])

    def test_only_unstarted_rows(self):
        roster=[dict(episode_uid=str(i)) for i in range(92)]
        prior=[dict(uid=str(i)) for i in reversed(range(13))]
        self.assertEqual(pending(roster,prior,"13"),roster[14:])
        with self.assertRaises(ValueError):pending(roster,prior,"1")
        with self.assertRaises(ValueError):pending(roster,prior+prior[:1],"13")
        with self.assertRaises(ValueError):pending(roster,prior,"999")
