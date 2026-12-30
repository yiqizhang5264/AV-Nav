from pathlib import Path
from types import SimpleNamespace as Obj
import ast
import contextlib
import io
import os
import sys
import textwrap
import tempfile
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_binding_live as z


def samples(offset=0.):
    x,y=np.mgrid[0:7,0:7].reshape(2,-1)*.05
    return np.column_stack((x+offset,y,np.ones_like(x),np.ones_like(x)))


class Map:
    def __init__(self):
        self.reset()
        self.new=samples()

    def reset(self):
        self.clouds={}

    def has_object(self,name):
        return name in self.clouds and len(self.clouds[name])>0

    def update_map(self,name,*args):
        if self.new is not None:
            self.clouds[name]=np.vstack([self.clouds.get(name,np.empty((0,4))),self.new])


class BindTest(unittest.TestCase):
    def setUp(self):
        self.m=Map()
        self.p=Obj(fist_detect=True,_target_object='bed',_num_steps=12,
                   _object_map=self.m,_obstacle_map=object(),_reconcile_records=[])
        self.b=z.Binder()

    def vote(self,skip=False,reset=False):
        p,b=self.p,self.b
        b.begin(p)
        self.assertTrue(b.ask(p,0,None,force=reset))
        p._reconcile_records=[('a','yes'),('b','no'),('new','yes')]
        b.yes(p)
        if reset:
            self.m.reset()
        if not skip:
            b.write(p,'bed')
        b.end(p)
        self.assertEqual(p._reconcile_records,[('b','no')]+([('new','yes')] if b.votes else []))
        return p._binding_receipt['queries'][0]['result']

    def test_offset_yes_not_permission(self):
        self.assertEqual(self.vote(skip=True),'positive_not_written')
        self.assertTrue(self.p.fist_detect)
        self.assertTrue(self.b.ask(self.p,0,samples()))

    def test_silent_skip_cannot_claim_old_points(self):
        self.m.clouds['bed']=samples()
        self.m.new=None
        self.assertEqual(self.vote(),'no_append')
        self.assertTrue(self.p.fist_detect)
        self.assertTrue(self.b.ask(self.p,1,samples()))

    def test_depth_and_sparse(self):
        self.m.new[:,-1]=.3
        self.assertEqual(self.vote(),'unsupported_append')
        self.m.new=samples()[:z.MIN-1]
        self.assertEqual(self.vote(),'unsupported_append')
        self.assertFalse(self.m.has_object('bed'))

    def test_reuse_same_but_not_nearby(self):
        self.assertEqual(self.vote(),'committed')
        self.assertFalse(self.b.ask(self.p,1,samples(.01)))
        self.b.write(self.p,'bed')
        self.assertEqual(self.b.logs[-1]['result'],'reused')
        self.assertTrue(self.b.ask(self.p,1,samples(.65)))
        above=samples()
        above[:,2]+=.25
        self.assertTrue(self.b.ask(self.p,1,above))

    def test_two_competing_surfaces(self):
        self.vote()
        self.m.new=samples(.5)
        self.vote()
        self.assertTrue(self.b.ask(self.p,0,np.vstack([samples(),samples(.5)[:25]])))
        self.assertFalse(self.b.ask(self.p,0,samples(.5)))

    def test_actual_write_must_match(self):
        self.vote()
        self.assertFalse(self.b.ask(self.p,0,samples()))
        self.m.new=samples(.5)
        self.b.write(self.p,'bed')
        np.testing.assert_array_equal(self.m.clouds['bed'],samples())

    def test_screen_and_reset(self):
        self.vote()
        self.m.clouds['bed']=samples(.01)
        self.assertTrue(self.b.ask(self.p,0,samples()))
        self.vote()
        self.assertEqual(self.vote(reset=True),'committed')
        self.assertEqual(len(self.b.anchors),1)
        self.m.reset()
        self.assertTrue(self.b.ask(self.p,0,samples()))

    def test_floor_and_source_guard(self):
        self.vote()
        self.p._obstacle_map=object()
        self.assertTrue(self.b.ask(self.p,0,samples()))
        with self.assertRaises(RuntimeError):
            z.adapt('pass')


if os.getenv('BIND_POLICY_SRC'):
    class DeploymentTest(unittest.TestCase):
        def test_exact_deployment_both_branches(self):
            import cv2
            source=Path(os.environ['BIND_POLICY_SRC']).read_bytes()
            self.assertEqual(z.hashlib.sha256(source).hexdigest(),z.POLICY_SHA)
            src=source.decode()
            node,=[n for n in ast.walk(ast.parse(src))
                   if isinstance(n,ast.FunctionDef) and n.name=='_update_object_map']
            method=textwrap.dedent('\n'.join(src.splitlines()[node.lineno-1:node.end_lineno]))
            rgb=np.zeros((32,32,3),np.uint8)
            m=Map()
            m.get_best_object=lambda *a: np.array([2.,2.])
            m.get_target_cloud=lambda key:m.clouds[key]
            m._extract_object_cloud=lambda *a:samples()[:,:3]
            m.update_explored=lambda *a:None
            p=Obj(fist_detect=True,double_detect=False,_use_vqa=True,_object_map=m,
                  _target_object='bed',_obstacle_map=object(),_num_steps=1,
                  _observations_cache={'robot_xy':np.zeros(2)},counter=0,
                  _mobile_sam=Obj(segment_bbox=lambda *a:np.ones((32,32),np.uint8)))
            def answer(*args):
                p._reconcile_records.append(('selected','yes'))
                return 'yes'
            p.openai_client=Obj(detection_refinement=answer,detection_choise=lambda *a:'red')
            scope=dict(cv2=cv2,np=np,parse_vqa_binary_answer=lambda a:a,
                       transform_points=lambda tf,x:x,get_fov=lambda *a:0)
            with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
                fnfile=Path(tmp)/'test_method.py'
                fnfile.write_text('from __future__ import annotations\n'+method)
                exec(compile(fnfile.read_text(),str(fnfile),'exec'),scope)
                fn=z.build(scope['_update_object_map'])
                p.result_path=tmp
                for n,offset,expected in [(1,True,'positive_not_written'),(1,False,'committed'),
                                          (1,False,'reused'),(2,True,'positive_not_written'),
                                          (2,False,'committed')]:
                    p.double_detect=n==2
                    p._reconcile_records=[]
                    p.too_offset=lambda mask:offset
                    p._get_object_detections=lambda im:(Obj(logits=[1]*n,phrases=['bed']*n,
                        boxes=np.ones((n,4))*.3),Obj(logits=[]))
                    fn(p,rgb,np.ones((32,32))*.5,np.eye(4),.1,5.,10.,10.)
                    self.assertEqual(p._binding_receipt['queries'][0]['result'],expected)
                    self.assertEqual(p.fist_detect,offset)
                    self.assertEqual(len(p._reconcile_records),int(expected=='committed'))
