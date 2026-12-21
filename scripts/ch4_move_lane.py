"""Transfer one idle lane of the live 0.5% queue; keep the other trial in flight.

The replacement supervisor writes a fresh directory.  Only the exact stopped
dispatcher is retired after the running child has exited.  No episode is reset
unless the original worker exited without a terminal record.
"""
import argparse
from collections import deque, Counter
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time
import traceback

import ch4_live92 as b
from ch4_live92 import read, write, require, head, sha
from ch4_continue_side import process, POLICY_COMMIT, NEW_SHA, FILE, HERE

OLD = "755f4865a1d0f2aca83da2f63e2044d4af974abb"
HARNESS_SHA = "de939c755299c1c33df08a838f4518c531aa6a40b131d6efd7af2661b4cd5dd2"


def lines(p):
    return [json.loads(x) for x in p.read_bytes().splitlines()]


def replay(ids, events):
    pending, inflight, done, attempts = deque(ids), {}, set(), Counter()
    require(len(set(ids)) == len(ids), "duplicate uid")
    for e in events:
        lane, stage, uid = e["gpu"], e["stage"], e.get("uid")
        if stage == "running":
            require(lane not in inflight and pending and uid == pending.popleft(), "dispatch order")
            attempts[uid] += 1
            require(attempts[uid] == e["attempt"], "attempt order")
            inflight[lane] = uid
        elif stage in ("verified", "infrastructure_or_audit_error"):
            require(inflight.pop(lane, None) == uid and uid not in done, "mismatched receipt")
            if stage == "verified":
                done.add(uid)
            else:
                require(e["retry"] and attempts[uid] < 3, "unresolved trial")
                pending.append(uid)
    parts = list(pending) + list(inflight.values()) + list(done)
    require(Counter(parts) == Counter(ids), "queue partition")
    return list(pending), inflight, done, dict(attempts)


def paused(a, q):
    pid = q["pid"]
    d = Path("/proc") / str(pid)
    st = process(pid)
    argv = (d / "cmdline").read_bytes().split(b"\x00")
    require(st["state"] == "T" and st["ticks"] == a.ticks and
            b"scripts/ch4_continue_side.py" in argv and str(a.source).encode() in argv
            and head((d / "cwd").resolve()) == OLD, "wrong source supervisor")
    return pid


def snapshot(a):
    src, dst = a.source, a.out
    require(not dst.exists() and dst.parent == src.parent, "use a fresh sibling directory")
    q, s = read(src / "queue.json"), read(src / "progress.json")
    policy = Path(q["policy_path"])
    require(q["supervisor"] == OLD and q["gpus"] == [0,3] and q["commit"] == head(policy) == POLICY_COMMIT
            and q["hook"] == b.LATEST and q["hook_sha256"] == b.LATEST_SHA == sha(policy/"scripts/ch4_reconcile.py")
            and q["sector_sha256"] == NEW_SHA == sha(policy/"scripts"/FILE) and q["env"] == b.ENV
            and q["side_unknown_fraction"] == .005 and q["per_band_max_unknown"] == 76, "policy mismatch")
    require(Path.cwd() == HERE and sys.executable == b.PY and sha(b.HARNESS/"services.py") == HARNESS_SHA,
            "wrong environment")
    for repo in (HERE,policy):
        require(not b.sp.check_output(["git","-C",str(repo),"status","--porcelain"]), "dirty checkout")
    pid = paused(a,q)
    base = read(src / "boundary.json")
    h = q["previous"]
    strict = lines(Path(h["source"])/"results.jsonl") + [read(src/"boundary_verified.json")]
    require(base["previous"] == h and [r["uid"] for r in strict] == base["excluded_uids"]
            and len(set(base["excluded_uids"])) == len(strict) == h["verified"]
            and sum(r["success"] for r in strict) == h["success"], "strict receipts")
    require([r for r in b.inventory(src) if r["episode_uid"] not in base["excluded_uids"]] == q["rows"],
            "inventory mismatch")
    by_id = {r["episode_uid"]:r for r in q["rows"]}
    pending, active, done, attempts = replay(list(by_id),lines(src/"events.jsonl"))
    results = lines(src/"results.jsonl")
    require(done == {v["uid"] for v in results} and len(done) == len(results) == s["verified"]
            and s["success"] == sum(v["success"] for v in results)
            and not s["unresolved"] and len(pending) == s["pending"], "progress mismatch")
    for r in results:
        require(r["sector_sha256"] == NEW_SHA and r["side_unknown_fraction"] == .005 and
                read(Path(r["path"]).parent/"verified.json") == r, "side receipt")
    live = s["workers"]["3"]
    require(s["workers"]["0"]["stage"]=="waiting_resources" and live["stage"]=="running"
            and active=={3:live["uid"]} and len(pending)>0,"expected idle 0 and running 3")
    require(all((f/"released.json").is_file() for d in (src/"services").glob("gpu0_*")
                for f in (d/"vision",d/"qwen")), "GPU 0 lease not released")
    for uid in pending:
        d = src/"episodes"/Path(by_id[uid]["spec"]).stem
        require(len(list(d.glob("attempt_*"))) == attempts.get(uid,0) and
                not any(d.glob("attempt_*/run/executed.json")), "cannot repeat terminal trial")
    uid = live["uid"]
    run = Path(live["run"])
    require(run==src/"episodes"/Path(by_id[uid]["spec"]).stem/f"attempt_{attempts[uid]:02d}"/"run", "active path")
    launch=read(run.parent/"launch.json")
    require(launch["gpu"]==3 and launch["commit"]==POLICY_COMMIT and launch["uid"]==uid and
            launch["cmd"][-1]==q["hook"] and read(run/"birth.json")["sources"][FILE]==NEW_SHA, "launch mismatch")
    chat, vision = Path(launch["chat"]), Path(launch["vision"])
    require(chat.parent==vision.parent and chat.parent.parent==src/"services" and chat.parent.name.startswith("gpu3_")
            and chat.name=="qwen" and vision.name=="vision", "wrong private leases")
    child = read(run.parent/"pid.json")["pid"]
    st=process(child)
    require(st["parent"]==pid and st["ticks"]==a.child_ticks,"wrong retained child")
    previous=dict(verified=len(strict)+len(done),success=h["success"]+s["success"],source=str(src),
                  strict=h,side_verified=len(done),side_success=s["success"],side_unknown_fraction=.005)
    require(previous["verified"]+len(pending)+1==92,"coverage")
    return q, previous, [by_id[x] for x in pending], by_id[uid], live, launch, child, attempts


raw_collect = b.collect


def checked(run,*args,**kwargs):
    require(read(run/"birth.json")["sources"][FILE]==NEW_SHA,"depth implementation changed")
    return dict(raw_collect(run,*args,**kwargs),side_unknown_fraction=.005,sector_sha256=NEW_SHA)


def retire(a,q,launch):
    pid=paused(a,q)
    leases=[Path(launch[k]) for k in ("chat","vision")]
    for folder in leases:
        if not (folder/"released.json").exists():
            (folder/"release.request").touch(exist_ok=True)
    for _ in range(90):
        if all((f/"released.json").exists() for f in leases):
            break
        time.sleep(2)
    else:
        raise TimeoutError("old GPU3 services did not acknowledge")
    paused(a,q)
    os.kill(pid,signal.SIGTERM)
    os.kill(pid,signal.SIGCONT)
    for _ in range(100):
        if not Path(f"/proc/{pid}").exists() or process(pid)["state"]=="Z":
            return
        time.sleep(.1)
    raise RuntimeError("old supervisor did not exit")


class Transfer(b.Batch):
    def __init__(self,a,snap):
        self.a,self.snap=a,snap
        q,previous,pending,row,live,launch,child,attempts=snap
        super().__init__(a.out,pending,[1,3])
        self.previous=previous
        self.total+=1
        self.prior_attempts={r["episode_uid"]:attempts.get(r["episode_uid"],0) for r in [row]+pending}
        self.event(3,"running",uid=live["uid"],attempt=live["attempt"],run=live["run"],inherited=True)

    def finish_retained(self):
        q,_,_,row,live,launch,child,_=self.snap
        uid,run=live["uid"],Path(live["run"])
        while True:
            st=process(child)
            require(st["parent"]==q["pid"] and st["ticks"]==self.a.child_ticks, "retained worker changed")
            if st["state"]=="Z":
                break
            time.sleep(5)
        paused(self.a,q)
        write(self.root/"retained_exit.json",dict(uid=uid,child=child,status=st,time=time.time()))
        if st["status"]!=0:
            retry=live["attempt"]<3 and not (run/"executed.json").exists()
            with self.lock:
                if retry:
                    self.todo.append(row)
                else:
                    self.unresolved[uid]=str(run)
                self.event(3,"infrastructure_or_audit_error",uid=uid,retry=retry,status=st["status"])
        else:
            result=checked(run,row,POLICY_COMMIT,Path(launch["chat"]),launch["first_call"],expected_hook=b.LATEST)
            result.update(path=str(run),gpu=3,global_index=int(row["global_index"]),category=row["target_category"],
                          source_tag=row["failure_reason"],baseline_policy_diff=int(row["policy_diff"]))
            write(self.root/"retained_verified.json",result)
            with self.lock:
                self.results[uid]=result
                with (self.root/"results.jsonl").open("a") as f:
                    f.write(json.dumps(result)+"\n")
                self.event(3,"verified",uid=uid,steps=result["steps"],success=result["success"])
        retire(self.a,q,launch)
        write(self.root/"retired.json",dict(pid=q["pid"],time=time.time()))

    def work(self,gpu):
        if gpu==3:
            try:
                self.finish_retained()
            except Exception:
                (self.root/"handoff_error.log").write_text(traceback.format_exc())
                uid=self.snap[3]["episode_uid"]
                with self.lock:
                    if uid not in self.results and self.snap[3] not in self.todo:
                        self.unresolved[uid]="check retained worker"
                    self.event(gpu,"handoff_error",uid=uid)
                raise
        super().work(gpu)


def main():
    p=argparse.ArgumentParser()
    for key in ("source","out"):
        p.add_argument(key,type=lambda s:Path(s).resolve())
    p.add_argument("--ticks",type=int,required=True)
    p.add_argument("--child-ticks",type=int,required=True)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    snap=snapshot(a)
    q,previous,pending,row,live,launch,child,attempts=snap
    b.POLICY,b.COMMIT,b.HOOK,b.collect=Path(q["policy_path"]),POLICY_COMMIT,b.LATEST,checked
    sys.path.insert(0,str(b.HARNESS))
    import services
    b.services=services
    print("previous",previous["verified"],"active",live["uid"],"pending",len(pending),"next",pending[0]["episode_uid"],
          "retries",[r["episode_uid"] for r in pending if attempts.get(r["episode_uid"])],
          "GPU 1 MiB",services.free(1),"dino",services.ready(14181,"gdino"),flush=True)
    if a.check:
        return
    a.out.mkdir()
    shutil.copytree(a.source/"inventory",a.out/"inventory")
    write(a.out/"migration.json",dict(argv=sys.argv,source=str(a.source),source_pid=q["pid"],child=child,live=live,
          sha256={k:sha(a.source/k) for k in ("queue.json","events.jsonl","results.jsonl","progress.json")},
          prior_attempts=attempts,waiting_order=[x["episode_uid"] for x in pending]))
    write(a.out/"queue.json",dict(q,rows=[row]+pending,supervisor=head(HERE),gpus=[1,3],started=time.time(),
          pid=os.getpid(),previous=previous,requested="retain_active_3_move_idle_0_to_1"))
    Transfer(a,snap).run()


if __name__=="__main__":
    main()
