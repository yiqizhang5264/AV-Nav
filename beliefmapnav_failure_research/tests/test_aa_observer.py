import ast
import builtins
import hashlib
import json
import os
from pathlib import Path
from types import CodeType, FunctionType, SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch
import zlib

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import aa_observer as aa


class ObserverTests(unittest.TestCase):
    def test_identity_preserving_hook(self):
        src="def step(self, f, x):\n    a=f(x)\n    return a\n"
        transform=aa.AddObservations({-2:"result",3:"return"})
        tree=transform.visit(ast.parse(src))
        calls=[]
        env={"_bmn_aa_observe":lambda kind,state,values: calls.append((kind,values["a"]))}
        exec(compile(tree,"example.py","exec"),env)
        item=object()
        self.assertIs(env["step"](None,lambda x:x,item),item)
        self.assertEqual(calls,[("result",item),("return",item)])
        def raises(_):
            raise ArithmeticError
        with self.assertRaises(ArithmeticError):
            env["step"](None,raises,None)
        self.assertEqual(len(calls),2)

    def test_trace_rows_and_explicit_pruning_and_resets(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"trace"
            rec=aa.Recorder(path,"scene:83")
            cloud=SimpleNamespace(clouds={},last_target_coord=None)
            st=SimpleNamespace(_num_steps=0,mode=None,navigation_steps=21,_try_to_navigate_step=40,
                               _cur_floor_index=0,_object_map=cloud)
            rec.call("begin",st,{})
            det=SimpleNamespace(phrases=["toilet"],logits=[0.9])
            mask=np.array([[0,1],[0,1]],dtype=np.uint8)
            z1=np.array([[2.,3.,1.,.5],[2.,3.,1.1,1.]])
            z2=np.array([[2.,3.,2.,1.]])
            for i,chunk in enumerate((z1,z2),1):
                rec.call("mask",st,dict(idx=0,detections=det,object_mask=mask,bbox_denorm=[0,0,2,2]))
                cloud.clouds["t"]=chunk if i==1 else np.concatenate((z1,chunk))
                rec.call("append",cloud,dict(global_cloud=chunk,object_name="t"))
            cloud.last_target_coord=np.array([2.,3.])
            rec.call("new_best",cloud,dict(target_class="t",closest_point_2d=cloud.last_target_coord))
            self.assertEqual(rec.last_source["source_ids"],[1,2])
            self.assertEqual(rec.last_source["z_range"],[1.1,2.0])
            rec.call("prune",cloud,dict(obj="t",range_id=.5))
            cloud.clouds["t"]=cloud.clouds["t"][1:]
            rec.call("near_limit",st,dict(g=cloud.last_target_coord))
            cloud.clouds={}
            rec.call("reset_done",st,{})
            st.mode="explore"
            rec.call("action",st,dict(robot_xy=[0,0],goal=None,action_numpy=2))
            rec.stream.close()
            lines=[json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(lines[1]["action"],2)
            self.assertEqual(lines[1]["events"][-2]["counter"],21)
            self.assertEqual(lines[1]["events"][-3]["removed"],[[1,1]])
            snapshot=lines[1]["events"][0]["mask"]
            packed=zlib.decompress((rec.mask_dir/snapshot["file"]).read_bytes())
            restored=np.unpackbits(np.frombuffer(packed,dtype=np.uint8))[:mask.size].reshape(mask.shape)
            np.testing.assert_array_equal(restored,mask)
            self.assertEqual(len(rec.row_sources),0)
            with self.assertRaises(FileExistsError):
                aa.Recorder(path,"scene:83")

    def test_guards_modified_source(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"mock.py"
            path.write_text("def f(): return 10\n",encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"Unexpected active source"):
                aa.instrument(aa.POLICY,path)
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            with patch.dict(aa.DIGESTS,{aa.POLICY:digest}):
                with self.assertRaisesRegex(ValueError,"Missing observer sites"):
                    aa.instrument(aa.POLICY,path)

    def test_actual_pinned_modules(self):
        roots = (os.environ.get("BMN_V2_POLICY"),os.environ.get("BMN_V2_CLOUD"))
        if not all(roots):
            self.skipTest("Set BMN_V2_POLICY and BMN_V2_CLOUD to validate both deployment sources")
        for name,path in zip((aa.POLICY,aa.CLOUD),roots):
            self.assertEqual(aa.instrument(name,path).co_filename,path)

        def nested(code,name):
            return next(c for c in code.co_consts if isinstance(c,CodeType) and c.co_name==name)
        projected=np.array([[2.,0.,1.],[2.,1.,.2]],dtype=np.float64)
        plain=compile(Path(roots[1]).read_bytes(),roots[1],"exec",dont_inherit=True)
        traced=aa.instrument(aa.CLOUD,roots[1])
        prior=np.random.get_state()
        try:
            outputs=[]
            for code in (plain,traced):
                np.random.seed(123)
                state=SimpleNamespace(clouds={},_extract_object_cloud=lambda *args:projected,
                                      _get_closest_point=lambda cloud,center:cloud[0])
                context={"__builtins__":vars(builtins),"np":np,"too_offset":lambda mask:False,"transform_points":lambda tf,points:points,
                         "_bmn_aa_observe":lambda kind,obj,values:None}
                update=FunctionType(nested(nested(code,"ObjectPointCloudMap"),"update_map"),context)
                update(state,"toilet",np.ones((2,2)),np.ones((2,2)),np.eye(4),0.1,5.,10.,10.)
                outputs.append((state.clouds["toilet"],np.random.rand()))
            np.testing.assert_array_equal(outputs[0][0],outputs[1][0])
            self.assertEqual(outputs[0][1],outputs[1][1])
        finally:
            np.random.set_state(prior)


if __name__=="__main__":
    unittest.main()
