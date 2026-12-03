"""Run one closed-loop control or once-only spatial-blacklist release on the pinned v2 policy."""
import argparse
import ast
import atexit
import json
from pathlib import Path
import runpy
import sys

import aa_observer as aa
import audit_aa_blacklist_gate as offline
from build_episode_index import checksum


def current_gate_record(header, completed, partial, hit):
    """Apply the frozen offline rule to the observable prefix only.

    The two synthetic markers request a diagnostic answer for the spatial
    rejection whose original predicate has *already* evaluated true. No
    actual action, future observation or future mode is available here.
    The placeholder action is read only after scoring the current decision.
    """
    t=partial["t"]
    if t!=len(completed):
        raise ValueError("Gate received a discontinuous action prefix")
    current=dict(partial,events=[*partial["events"],hit,dict(kind="reset_done")],
                 action=0,mode=partial["mode_before"],goal_after=None)
    scored=offline.analyse(header,[*completed,current])
    last=scored["records"][-1]
    if last["t"]!=t:
        raise ValueError("Could not locate current decision in diagnostic rule")
    return last


class Once:
    def __init__(self,arm):
        if arm not in ("control","treatment"):
            raise ValueError("Expected control or treatment")
        self.arm=arm
        self.first=None
        self.n=0

    def decide(self,t,qualifies):
        first=qualifies and self.first is None
        if first:
            self.first=t
        release=first and self.arm=="treatment"
        self.n+=int(release)
        return first,release


def instrumented_policy(path):
    if checksum(path)!=aa.DIGESTS[aa.POLICY]:
        raise ValueError("Frozen v2 policy bytes changed")
    tree=ast.parse(path.read_bytes(),filename=str(path))
    branch,=[n for n in ast.walk(tree) if isinstance(n,ast.If) and n.lineno==285]
    # Preserve the deployed predicate and evaluate the probe only on a real
    # spatial hit. The original nonempty-list else still handles both caps.
    hook=ast.parse("not _bmn_gate_release(self, locals())",mode="eval").body
    branch.test=ast.copy_location(ast.BoolOp(op=ast.And(),values=[branch.test,hook]),branch.test)
    # Do not feed new, unlocated hook expressions through aa.AddObservations.
    # It instruments statements only; assign positions after modifying the tree.
    sites=dict(aa.SITES[aa.POLICY])
    sites[333]="after_goal_gate"
    transform=aa.AddObservations(sites)
    tree=transform.visit(tree)
    if transform.found!=sites.keys():
        raise ValueError(f"Failed to compile all observer positions: {sites.keys()-transform.found}")
    return ast.fix_missing_locations(tree)


def compile_policy(path):
    return compile(instrumented_policy(path),str(path),"exec",dont_inherit=True)


class Loader(aa.ObserveImports):
    def exec_module(self,mod):
        name=mod.__name__
        path=Path(mod.__spec__.origin)
        code=compile_policy(path) if name==aa.POLICY else aa.instrument(name,path)
        mod._bmn_aa_observe=self.recorder.call
        mod._bmn_gate_release=self.recorder.release
        exec(code,mod.__dict__)


class Recorder(aa.Recorder):
    def __init__(self,output,uid,gate_log,prefix_log,arm):
        from closed_loop_prefix import PrefixRecorder
        self.gate=Once(arm)
        paths=[Path(p) for p in (output,gate_log,prefix_log)]
        if len({p.resolve() for p in paths})!=len(paths) or any(p.exists() for p in paths):
            raise FileExistsError("All three output paths must be distinct and new")
        super().__init__(output,uid)
        self.gate_stream=Path(gate_log).open("x",encoding="utf-8",buffering=1)
        self.prefix=PrefixRecorder(Path(prefix_log),uid)
        self.header=dict(schema=1,uid=uid,source_sha256=aa.DIGESTS)
        self.completed=[]
        self.pending=None
        self.hits=0
        self.closed=False
        self.gwrite(dict(kind="header",schema=1,uid=uid,arm=arm,policy_sha256=aa.DIGESTS[aa.POLICY],
                         observer_sha256=checksum(Path(aa.__file__)),rule_sha256=checksum(Path(offline.__file__)),
                         hook_sha256=checksum(Path(__file__)),prefix_module_sha256=checksum(Path(sys.modules["closed_loop_prefix"].__file__))))

    def gwrite(self,event):
        self.gate_stream.write(json.dumps(event,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")

    def release(self,policy,v):
        if self.step is None or self.pending is not None:
            raise ValueError("Expected exactly one spatial decision in this step")
        goal=aa.vec(v["g"])
        if len(policy.invalied_navigation_goal)==0:
            raise ValueError("Spatial branch reached with an empty list")
        synthetic=dict(kind="blacklist_hit",goal=goal,best=self.last_source,before=len(self.row_sources),
                       counter=int(policy.navigation_steps),attempts=int(policy._try_to_navigate_step))
        row=dict(self.step,xy=aa.vec(v["robot_xy"]))
        rec=current_gate_record(self.header,self.completed,row,synthetic)
        first,release=self.gate.decide(row["t"],rec["witness"] is not None)
        if first:
            self.prefix.before_gate(policy,v,{k:rec[k] for k in ("t","anchor_t","goal","sample","witness")})
        self.hits+=1
        self.pending=dict(t=row["t"],events_before=len(row["events"]),resolved=False)
        self.gwrite(dict(kind="spatial_gate",t=row["t"],qualifies=rec["witness"] is not None,first_eligible=first,
                         release=release,eligibility=rec["eligibility"],anchor_t=rec["anchor_t"],goal=goal,
                         sample=rec["sample"],witness=rec["witness"],counter=synthetic["counter"],
                         attempts=synthetic["attempts"],robot_xy=row["xy"],mode_before=row["mode_before"],
                         prior_actions_sha256=rec["prior_actions_sha256"]))
        return release

    def call(self,marker,state,v):
        if marker=="after_goal_gate":
            if self.pending:
                self.pending["resolved"]=True
                suffix=self.step["events"][self.pending["events_before"]:]
                self.gwrite(dict(kind="gate_outcome",t=self.step["t"],goal_after_gate=aa.vec(v["goal"]),
                                 map_reset=any(e["kind"]=="reset_done" for e in suffix),
                                 entries_after=aa.vec(state.invalied_navigation_goal),
                                 counter=int(state.navigation_steps),attempts=int(state._try_to_navigate_step)))
            return
        if marker=="begin":
            super().call(marker,state,v)
            self.prefix.begin(state,v)
            return
        if self.step is None:
            return
        if marker=="action":
            step=self.step
            self.prefix.finish(state,v)
            super().call(marker,state,v)
            self.completed.append(step)
            if self.pending:
                if not self.pending["resolved"] or self.pending["t"]!=step["t"]:
                    raise ValueError("Unresolved gate branch")
                self.gwrite(dict(kind="gate_action",t=step["t"],mode=step["mode"],action=step["action"]))
                self.pending=None
            return
        self.prefix.event(marker,state,v)
        super().call(marker,state,v)
        if marker in ("near_limit","attempt_limit"):
            self.gwrite(dict(kind="insert",t=self.step["t"],reason=marker,goal=aa.vec(v["g"]),
                             floor=int(state._cur_floor_index)))

    def close(self, completed=False):
        if self.closed:
            return
        self.gwrite(dict(kind="close",steps=len(self.completed),spatial_hits=self.hits,
                         first_eligible_step=self.gate.first,release_count=self.gate.n,
                         completed=bool(completed and self.step is None and self.pending is None)))
        self.prefix.close()
        self.stream.close()
        self.gate_stream.close()
        self.closed=True


def install(output,uid,gate_log,prefix_log,arm):
    if set(aa.DIGESTS).intersection(sys.modules):
        raise RuntimeError("Install before the tracked modules are imported")
    rec=Recorder(output,uid,gate_log,prefix_log,arm)
    sys.meta_path.insert(0,Loader(rec))
    atexit.register(rec.close)
    return rec


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--uid",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--gate-log",type=Path,required=True)
    p.add_argument("--prefix-log",type=Path,required=True)
    p.add_argument("--arm",choices=["control","treatment"],required=True)
    p.add_argument("entry",type=Path)
    p.add_argument("arguments",nargs=argparse.REMAINDER)
    a=p.parse_args()
    rec=install(a.output,a.uid,a.gate_log,a.prefix_log,a.arm)
    entry=a.entry.resolve()
    sys.path.insert(0,str(entry.parent))
    sys.argv=[str(entry),*a.arguments]
    try:
        runpy.run_path(str(entry),run_name="__main__")
    except BaseException:
        rec.close(False)
        raise
    else:
        rec.close(True)


if __name__=="__main__":
    main()
