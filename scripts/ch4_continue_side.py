"""Finish the one already dispatched strict trial, then run the disjoint pending roster.

Old receipts are read only. An output tree for this continuation is created once.
Use a stopped dispatcher PID, NOT the process group. The independent worker and
its models must run until the wrapper has exited successfully.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import ch4_live92 as b
from ch4_live92 import read, write, require, sha, head

POLICY_COMMIT = "79ac5dc97085d6d259ce326c01ee10fbe83c9839"
NEW_SHA = "bb9f279a21d3a001a012a19ab8b78df09f59562d2a50cffe27a95a69d74d9956"
OLD_SHA = "8645139951ab07091ebc3f617ababadbfae215873f1395d7ab1cd33cde49f1ee"
FILE = "ch4_sector_live.py"
HERE = Path(__file__).resolve().parents[1]


def process(pid):
    require(pid>1, "need a specific child or dispatcher pid")
    d=Path("/proc")/str(pid)
    require(d.stat().st_uid==os.getuid(), "different owner")
    parts=(d/"stat").read_text().rsplit(") ",1)[1].split()
    return dict(state=parts[0],parent=int(parts[1]),ticks=int(parts[19]),status=int(parts[49]))


def paused(source,queue,ticks):
    pid=queue["pid"]
    stat=process(pid)
    args=(Path("/proc")/str(pid)/"cmdline").read_bytes().split(b"\0")
    require(stat["ticks"]==ticks and stat["state"]=="T" and str(source).encode() in args
            and b"scripts/ch4_live92.py" in args and b"--reconcile-latest" in args,
            "only the paused source dispatcher may be retired")
    return pid


def pending(roster,prior,active):
    ids=[r["episode_uid"] for r in roster]
    completed={r["uid"] for r in prior}
    require(len(set(ids))==len(ids)==92 and len(completed)==len(prior)
            and active not in completed and active in ids and completed<=set(ids),"bad exclusions")
    return [r for r in roster if r["episode_uid"] not in completed and r["episode_uid"]!=active]


def start_snapshot(a):
    require(sys.executable==b.PY and Path.cwd()==HERE, "wrong interpreter or working directory")
    require(head(a.policy)==POLICY_COMMIT and sha(a.policy/"scripts"/FILE)==NEW_SHA
            and sha(a.policy/"scripts/ch4_reconcile.py")==b.LATEST_SHA,"policy mismatch")
    require(sha(b.HARNESS/"services.py")=="de939c755299c1c33df08a838f4518c531aa6a40b131d6efd7af2661b4cd5dd2",
            "wrong service launcher")
    for folder in (HERE,a.policy):
        require(not subprocess.check_output(["git","-C",str(folder),"status","--porcelain"]),"dirty checkout")
    src=a.source
    queue=read(src/"queue.json")
    require(queue["commit"]==b.RECONCILE_COMMIT and queue["hook"]==b.LATEST
            and queue["hook_sha256"]==b.LATEST_SHA and queue["gpus"]==[0,3] and queue["env"]==b.ENV,
            "unrecognised source configuration")
    require(sha(Path(queue["policy_path"])/"scripts"/FILE)==OLD_SHA,"source check changed")
    pid=paused(src,queue,a.ticks)
    roster=b.inventory(src)
    require(roster==queue["rows"],"queue order differs")
    prior=[json.loads(s) for s in (src/"results.jsonl").read_text().splitlines()]
    state=read(src/"progress.json")
    live=[v for v in state["workers"].values() if v["stage"]=="running"]
    require(len(live)==1 and state["verified"]==len(prior) and not state["unresolved"],"unsettled queue")
    lane=live[0]
    active=lane["uid"]
    todo=pending(roster,prior,active)
    require(len(todo)==a.remaining and active==a.uid,"boundary moved")
    started={int(d.name) for d in (src/"episodes").iterdir() if d.is_dir()}
    require(started=={int(r["global_index"]) for r in roster if r not in todo},"unexpected episode folders")
    row=next(x for x in roster if x["episode_uid"]==active)
    run=Path(lane["run"])
    require(run==src/"episodes"/Path(row["spec"]).stem/f"attempt_{lane['attempt']:02d}"/"run","bad active path")
    launch=read(run.parent/"launch.json")
    require(launch["commit"]==queue["commit"] and launch["uid"]==active and
            launch["cmd"][-1]==queue["hook"] and launch["gpu"]==lane["gpu"],"active identity")
    services=[d/s for d in (src/"services").glob("gpu*") for s in ("qwen","vision")]
    require(Path(launch["chat"]) in services and Path(launch["vision"]) in services
            and all((d/"ready.json").is_file() for d in services),"old service mismatch")
    child=read(run.parent/"pid.json")["pid"]
    stat=process(child)
    require(stat["parent"]==pid and stat["ticks"]==a.child_ticks,"worker identity mismatch")
    return queue,prior,row,todo,run,launch,services,child


def log_progress(a,run,child):
    last=None
    while True:
        st=process(child)
        require(st["ticks"]==a.child_ticks and st["parent"]==read(a.source/"queue.json")["pid"],"changed worker")
        if st["state"]=="Z":
            require(st["status"]==0,"active wrapper exited with a nonzero status")
            return st
        steps=(run/"prefix.jsonl").read_bytes().count(b"\n")
        if steps!=last:
            print(time.ctime(),"waiting for strict terminal",a.uid,steps,flush=True)
            last=steps
        time.sleep(10)


def finish(a,queue,prior,row,todo,run,launch,services,child):
    out=a.out
    st=log_progress(a,run,child)
    pid=paused(a.source,queue,a.ticks)
    require(not (run.parent/"failure.log").exists() and
            read(run/"birth.json")["sources"][FILE]==OLD_SHA,"wrong current trial")
    result=b.collect(run,row,queue["commit"],Path(launch["chat"]),launch["first_call"],expected_hook=b.LATEST)
    result.update(path=str(run),gpu=launch["gpu"],global_index=int(row["global_index"]),
                  category=row["target_category"],source_tag=row["failure_reason"],
                  baseline_policy_diff=int(row["policy_diff"]))
    write(out/"boundary_verified.json",result)
    previous=dict(verified=len(prior)+1,success=sum(x["success"] for x in prior)+result["success"],
                  side_unknown_fraction=0.0,source=str(a.source),boundary=a.uid)
    require(pending(queue["rows"],prior,a.uid)==todo and previous["verified"]+len(todo)==92,"invalid split")
    write(out/"boundary.json",dict(worker=child,observed_status=st,dispatcher=pid,previous=previous,
        source_receipts_sha=sha(a.source/"results.jsonl"),source_queue_sha=sha(a.source/"queue.json"),
        excluded_uids=[r["uid"] for r in prior]+[a.uid],at=time.time(),boundary_run=str(run)))
    print("verified strict terminal",a.uid,result["steps"],result["success"],flush=True)
    # Release only this queue's private endpoints, never the shared DINO service.
    for d in services:
        if not (d/"released.json").exists():(d/"release.request").touch(exist_ok=True)
    until=time.monotonic()+150
    while not all((d/"released.json").exists() for d in services):
        require(time.monotonic()<until,"inspect release acknowledgments")
        time.sleep(2)
    paused(a.source,queue,a.ticks)
    # SIGTERM is queued before SIGCONT so neither lane can dispatch another strict episode.
    os.kill(pid,signal.SIGTERM)
    os.kill(pid,signal.SIGCONT)
    for _ in range(100):
        if not Path(f"/proc/{pid}").exists() or process(pid)["state"]=="Z":break
        time.sleep(.1)
    else:raise RuntimeError("source dispatcher still present")
    require(not any((a.source/"episodes"/Path(x["spec"]).stem).exists() for x in todo),
            "a pending row already started")
    return previous


def launch_next(a,queue,todo,previous):
    b.POLICY,b.COMMIT,b.HOOK=a.policy,POLICY_COMMIT,b.LATEST
    sys.path.insert(0,str(b.HARNESS))
    import services
    b.services=services
    original=b.collect
    def checked(run,*args,**kwargs):
        require(read(run/"birth.json")["sources"][FILE]==NEW_SHA,"wrong side-depth implementation")
        return dict(original(run,*args,**kwargs),side_unknown_fraction=.005,sector_sha256=NEW_SHA)
    b.collect=checked
    write(a.out/"queue.json",dict(rows=todo,env=b.ENV,commit=b.COMMIT,supervisor=head(HERE),
          gpus=queue["gpus"],started=time.time(),pid=os.getpid(),roster_sha=b.ROSTER,requested="remaining_only",
          hook=b.HOOK,policy_path=str(b.POLICY),hook_sha256=b.LATEST_SHA,sector_sha256=NEW_SHA,
          previous=previous,side_unknown_fraction=.005,per_band_max_unknown=76))
    batch=b.Batch(a.out,todo,queue["gpus"])
    batch.previous=previous
    batch.run()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","policy","out"):p.add_argument(key,type=lambda v:Path(v).resolve())
    p.add_argument("--uid",required=True)
    for flag in ("ticks","child-ticks","remaining"):p.add_argument("--"+flag,type=int,required=True)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    snap=start_snapshot(a)
    queue,prior,row,todo,run,_,_,child=snap
    require(not a.out.exists() and a.out.parent==a.source.parent,"use a new sibling output")
    print("strict worker",child,a.uid,"already complete",len(prior),"remaining",len(todo),
          "next",[x["episode_uid"] for x in todo[:3]],flush=True)
    if a.check:return
    a.out.mkdir()
    shutil.copytree(a.source/"inventory",a.out/"inventory")
    write(a.out/"waiting.json",dict(argv=sys.argv,pid=os.getpid(),t=time.time(),source_run=str(run),
            uid=a.uid,policy=str(a.policy),commit=POLICY_COMMIT,supervisor=head(HERE),
            next_uids=[x["episode_uid"] for x in todo],side_unknown_fraction=.005))
    previous=finish(a,*snap)
    launch_next(a,queue,todo,previous)


if __name__=="__main__":main()
