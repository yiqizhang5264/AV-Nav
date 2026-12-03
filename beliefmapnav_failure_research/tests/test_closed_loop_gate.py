import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import closed_loop_gate as live
import audit_aa_blacklist_gate as offline


HEAD=dict(uid="any-scene:1",schema=1,source_sha256=live.aa.DIGESTS)


def row(t,reason,goal=.0,digest=None):
    sha=digest or hashlib.sha256(bytes([t])).hexdigest()
    sid=t+1
    loc=[goal,0.]
    best=dict(source_ids=[sid],z_range=[.5,.5])
    events=[dict(kind="mask",source=sid,camera=0,label="chair",score=.88),
            dict(kind="append",source=sid,before=0,after=100,trusted=100),
            dict(kind="lookup",goal=loc,source=best,class_points=100,floor=1),
            dict(kind=reason,best=best,goal=loc,before=100,counter=0,attempts=0),
            dict(kind="reset_done")]
    return dict(t=t,xy=[0,0],mode_before="explore",mode="explore",action=3,goal_after=None,
                views=[dict(camera=0,floor=1,rgb_sha256=sha,camera_xyz=[0,0,.7])],events=events)


class OnlineGateTests(unittest.TestCase):
    def check_trace(self,head,rows):
        full=offline.analyse(head,rows)
        expected={r["t"]:r for r in full["records"]}
        for r in rows:
            for i,e in enumerate(r["events"]):
                if e["kind"]!="blacklist_hit":
                    continue
                # Decisions made later in the step have not occurred yet.
                partial={k:v for k,v in r.items() if k not in ("action","goal_after","mode","events")}
                partial["events"]=r["events"][:i]
                rec=live.current_gate_record(head,rows[:r["t"]],partial,e)
                for k in ("t","anchor_t","prior_actions_sha256","sample","witness","eligibility"):
                    self.assertEqual(rec[k],expected[r["t"]][k])
        return full

    def test_prefix_equivalence_and_exactly_one_release(self):
        rows=[row(0,"near_limit"),row(1,"blacklist_hit",1.0),
              row(2,"blacklist_hit",1.01),row(3,"blacklist_hit",1.015),
              row(4,"blacklist_hit",1.8)]
        results=self.check_trace(HEAD,rows)["records"]
        for arm in ("control","treatment"):
            once=live.Once(arm)
            states=[once.decide(r["t"],r["witness"] is not None) for r in results]
            self.assertEqual([i for i,(first,_) in enumerate(states) if first],[1])
            self.assertEqual(once.n,int(arm=="treatment"))
            self.assertEqual(once.first,2)
            self.assertEqual([i for i,(_,allow) in enumerate(states) if allow],[1] if arm=="treatment" else [])

    def test_no_new_rgb_never_opens(self):
        rows=[row(0,"near_limit"),row(1,"blacklist_hit",1.0,"a"*64),row(2,"blacklist_hit",1.03,"a"*64)]
        scored=self.check_trace(HEAD,rows)
        self.assertIsNone(scored["first_eligible_step"])
        with self.assertRaises(ValueError):
            live.Once("invalid")
        with self.assertRaisesRegex(ValueError,"discontinuous"):
            live.current_gate_record(HEAD,[],rows[1],rows[1]["events"][-2])

    @unittest.skipUnless(os.getenv("BMN_V2_POLICY"),"requires exact v2 source")
    def test_deployed_hook_compiles(self):
        import numpy as np
        from validate_blacklist_gate import compile_gate,evaluate

        source=Path(os.environ["BMN_V2_POLICY"])
        self.assertIsNotNone(live.compile_policy(source))
        gate,=[n for n in ast.walk(live.instrumented_policy(source)) if isinstance(n,ast.If) and n.lineno==280]
        wrapped=ast.parse("def execute(self,goal,robot_xy,admit_once):\n    return goal\n")
        wrapped.body[0].body.insert(0,gate)
        hits=[]
        def probe(state,context):
            hits.append(1)
            return context["admit_once"]
        scope=dict(np=np,print=lambda *args:None,_bmn_gate_release=probe,_bmn_aa_observe=lambda *args:None)
        exec(compile(ast.fix_missing_locations(wrapped),str(source),"exec"),scope)
        switch=compile_gate(source,True)
        goal=np.array([1.,0.],dtype=np.float32)
        data=dict(xy=np.zeros(2,dtype=np.float32),goal=goal,entries=[[1.,0.]],
                  mode="explore",counter=0,attempts=0,last=None,min_distance=float("inf"))
        for entries,attempts,active,hit in [([[1.,0.]],0,False,True),([[1.,0.]],0,True,True),
                                           ([[1.,0.]],81,True,True),([],81,True,False),
                                           ([[-1.,0.]],0,True,False)]:
            inputs=dict(data,entries=entries,attempts=attempts)
            hits.clear()
            self.assertEqual(evaluate(switch,inputs,active),evaluate(scope["execute"],inputs,active))
            self.assertEqual(len(hits),int(hit))

    @unittest.skipUnless(os.getenv("BMN_OBSERVER_TRACES"),"requires passive raw observer traces")
    def test_every_archived_hit_matches_without_lookahead(self):
        for path in os.environ["BMN_OBSERVER_TRACES"].split(os.pathsep):
            rows=[json.loads(l) for l in Path(path).read_text().splitlines()]
            self.check_trace(rows[0],rows[1:])


if __name__=="__main__":
    unittest.main()
