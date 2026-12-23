"""Hand over the single 1908 queue to a scheduler with a second logical lane on GPU 3.

Only the dispatcher and its dedicated tmux monitor are frozen. Episode processes, Habitat, and private services
continue in their original worktrees. No task is dispatched until the exact
partition and the identities of all running wrappers have been validated.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import traceback
import ch4_live92 as b
import ch4_remaining as r
from ch4_live92 import read, write, head, require, sha
from ch4_move_lane import replay, lines, checked
from ch4_continue_side import HERE, NEW_SHA, POLICY_COMMIT, process

SOURCE = r.RUNS / "ch4_hm3dv1_remaining1908_20261222a"
SOURCE_REV = "bc910a4708b5975930a53159fd60d8d855830abb"
EXTRA = "3b"
PHYSICAL = {3:3, 1:1, 0:0, 2:2, EXTRA:3}
GAP = 90


def procdir(pid):
    return Path("/proc")/str(pid)


def command(pid):
    return (procdir(pid)/"cmdline").read_bytes().split(b"\0")[:-1]


def supervisor(q, args, frozen):
    pid = q["pid"]
    s = process(pid)
    require(pid == args.pid and s["ticks"] == args.ticks and
            (s["state"] == "T" if frozen else s["state"] in ("S","R","D")) and
            command(pid) == [os.fsencode(x) for x in [b.PY, "-Bu"]+q["argv"]] and
            q["argv"] == ["scripts/ch4_remaining.py", str(SOURCE), "--gpus", "3","1","0","2"] and
            head((procdir(pid)/"cwd").resolve()) == SOURCE_REV, "source dispatcher identity/state")
    return pid


def children(pid):
    return {int(item) for f in (procdir(pid)/"task").glob("*/children")
            for item in f.read_text().split()}


def dedicated_monitor(args, stopped):
    # tmux automatically sends SIGCONT to a stopped pane leader. This is the
    # dedicated, detached, log-to-file session created for the source batch only.
    pid=args.monitor
    st=process(pid)
    require(st["ticks"]==args.monitor_ticks and st["parent"]==1 and
            st["state"] in (("T",) if stopped else ("R","S")) and
            (procdir(pid)/"exe").resolve()==Path("/usr/bin/tmux") and
            process(args.pid)["parent"]==pid and children(pid)=={args.pid} and
            all((procdir(args.pid)/"fd"/str(fd)).resolve()==Path(str(SOURCE)+".supervisor.log")
                for fd in (1,2)),"not the sole log-to-file session")
    if not stopped:
        def tmux(*cmd):
            return subprocess.check_output(["tmux","-L","ch4rem1908a",*cmd],text=True,timeout=5).strip()
        require(tmux("list-panes","-a","-F","#{pid} #{session_name} #{pane_pid}")==
                f"{pid} ch4rem1908a {args.pid}" and not tmux("list-clients","-F","#{client_pid}"),
                "shared or attached tmux server")
    return pid


def stop_pid(pid):
    os.kill(pid,signal.SIGSTOP)
    for _ in range(100):
        if process(pid)["state"]=="T":
            return
        time.sleep(.02)
    raise TimeoutError("not stopped")


def resume_monitor(args):
    st=process(args.monitor)
    require(st["ticks"]==args.monitor_ticks,"changed monitor")
    if st["state"]=="T":
        os.kill(args.monitor,signal.SIGCONT)


def retire_dispatcher(args,q):
    parent=supervisor(q,args,True)
    dedicated_monitor(args,True)
    require(all(process(i)["state"]=="Z" for i in children(parent)), "live old child")
    os.kill(parent,signal.SIGTERM)
    os.kill(parent,signal.SIGCONT)
    for _ in range(150):
        if process(parent)["state"]=="Z":
            resume_monitor(args)
            return parent
        time.sleep(.1)
    raise TimeoutError("old dispatcher has not exited")


def partition(rows, events, results, status):
    by_id = {row["episode_uid"]:row for row in rows}
    require(len(rows) == len(by_id), "nonunique roster")
    pending, active, done, attempts = replay(list(by_id),events)
    require({s["uid"] for s in results} == done and len(done) == len(results) == status["verified"]
            and len(pending) == status["pending"] and not status["unresolved"] and pending,
            "inconsistent progress")
    for lane in (0,1,2,3):
        w = status["workers"][str(lane)]
        if lane in active:
            require(w["stage"] == "running" and w["uid"] == active[lane]
                    and w["attempt"] == attempts[w["uid"]], "inflight mismatch")
        else:
            require(w["stage"] == "waiting_resources", "transition in progress")
    require(3 in active and set(active) <= {0,1,2,3}, "primary GPU 3 must be running")
    return [by_id[u] for u in pending], active, attempts


def snapshot(args, q, rows, prior, lookup, frozen):
    pid = supervisor(q,args,frozen)
    status = read(SOURCE/"progress.json")
    results = lines(SOURCE/"results.jsonl")
    pending, active, attempts = partition(rows, lines(SOURCE/"events.jsonl"), results, status)
    require(status["overall"] == r.compare(prior+results,lookup), "incorrect accumulated metrics")
    for rec in results:
        run = Path(rec["path"])
        require(run.is_relative_to(SOURCE/"episodes") and read(run.parent/"verified.json")==rec,
                "missing completed receipt")
        r.terminal(run,rec,lookup[rec["uid"]],NEW_SHA)
    # A previously interrupted, nonterminal attempt can only occur once at the
    # back of the queue. Never retry a recorded STOP, timeout or ambiguous exit.
    paths = set()
    for uid,count in attempts.items():
        folder = SOURCE/"episodes"/Path(lookup[uid]["spec"]).stem
        for i in range(1,count+1):
            path = folder/f"attempt_{i:02d}"
            paths.add(path)
            require(read(path/"launch.json")["uid"]==uid,"attempt identity")
            if (i < count or uid not in active.values()) and not (path/"verified.json").exists():
                require((path/"failure.log").is_file() and not b.terminal_evidence(path/"run"),
                        "unresolved old terminal")
    require(paths == set((SOURCE/"episodes").glob("*/attempt_*")),"unstable dispatch")
    held = {}
    supervised = set()
    for lane,uid in active.items():
        w = status["workers"][str(lane)]
        row = lookup[uid]
        loc = SOURCE/"episodes"/Path(row["spec"]).stem/f"attempt_{w['attempt']:02d}"
        require(loc/"run"==Path(w["run"]) and not (loc/"exit.json").exists(),"active path")
        launch = read(loc/"launch.json")
        child = read(loc/"pid.json")["pid"]
        state = process(child)
        require(launch["commit"]==POLICY_COMMIT and launch["uid"]==uid and
                launch["gpu"]==lane and launch["cmd"][-1]==b.LATEST and
                str(loc/"run") in launch["cmd"] and str(b.check_spec(row)) in launch["cmd"] and
                state["parent"]==pid and state["state"] not in ("Z","T") and
                command(child)==[os.fsencode(x) for x in launch["cmd"]], "worker identity changed")
        service_dir = Path(launch["chat"]).parent
        require(service_dir.parent == SOURCE/"services" and service_dir.name.startswith(f"gpu{lane}_")
                and service_dir/"vision" == Path(launch["vision"])
                and service_dir/"qwen" == Path(launch["chat"]),"leases not private")
        pids = read(service_dir/"pids.json")
        require(set(pids)=={"vision","qwen"} and len(set(pids.values()))==2,"bad services")
        services = {}
        for name,spid in pids.items():
            folder = service_dir/name
            s = process(spid)
            require(s["parent"]==pid and os.fsencode(folder) in command(spid) and
                    (folder/"ready.json").is_file() and not (folder/"release.request").exists(),
                    "service not owned by this lane")
            services[name] = dict(pid=spid,ticks=s["ticks"])
        require(not supervised.intersection([child,*pids.values()]),"duplicate child")
        supervised.update([child,*pids.values()])
        held[lane] = dict(event=w,launch=launch,child=child,ticks=state["ticks"],services=services)
    require(children(pid)==supervised,"dispatcher has other children")
    supervisor(q,args,frozen)
    return pending,held,attempts,results


class DualLane(r.Lane):
    def __init__(self,root,lane):
        super().__init__(root,PHYSICAL[lane])
        self.lane=lane

    def vision_base(self):
        if self.lane == EXTRA:
            return b.pair_port(range(30000,32697,3))
        return super().vision_base()


def limits(lane, warm, degraded):
    if lane != EXTRA:
        return r.LIMITS["warm_mib" if warm else "cold_mib"]
    return ((12 if warm else 18) + (4 if degraded else 0))*1024


class Expanded(r.Remaining):
    slot_type = DualLane

    def __init__(self, root, args, q, prior, lookup, snap):
        pending, self.held, attempts, complete = snap
        self.old_args,self.old = args,q
        self.admission = threading.Lock()
        self.departed = set()
        self.last_start = 0.
        self.degraded = False
        self.shifted = len(complete)
        # Keep inherited wrappers outside the dispatchable deque at all times.
        super().__init__(root,pending,list(PHYSICAL),prior+complete,lookup)
        self.total += len(self.held)
        self.prior_attempts = attempts
        for lane,info in self.held.items():
            w = info["event"]
            self.event(lane,"running",uid=w["uid"],attempt=w["attempt"],run=w["run"],
                       inherited=True,original_start=w["t"],child=info["child"])
        require(self.total+self.previous["verified"]==2000,"coverage mismatch")

    def event(self,gpu,stage,**fields):
        if gpu in PHYSICAL:
            fields["physical_gpu"]=PHYSICAL[gpu]
            if PHYSICAL[gpu]==3 and stage=="infrastructure_or_audit_error":
                self.degraded=True
        return super().event(gpu,stage,**fields)

    def extra_status(self,rows,stage):
        status=super().extra_status(rows,stage)
        if stage in ("prepared","verified"):
            status["since_92"]=r.compare(self.prior[92:]+rows,self.lookup)
        return status

    def resources(self,slot,free):
        ok=super().resources(slot,free)
        if not ok:
            return False
        if slot.lane==EXTRA and free<limits(EXTRA,bool(slot.procs),self.degraded):
            if slot.procs:
                slot.stop()
            return False
        return True

    def admit(self,slot):
        if slot.gpu!=3:
            return super().admit(slot)
        # Serialize allocation, including a grace period for the first Habitat step.
        with self.admission:
            if time.monotonic()-self.last_start >= GAP and self.resources(slot,b.services.free(3)):
                slot.ready()
                free=b.services.free(3)
                if free>=limits(slot.lane,True,self.degraded) and r.ready(free,True,r.machine()):
                    self.last_start=time.monotonic()
                    return True
            with self.lock:
                self.event(slot.lane,"waiting_after_service_start",free_mib=b.services.free(3))
            return False

    def await_exit(self,info):
        while True:
            parent=process(self.old_args.pid)
            child=process(info["child"])
            require(parent["state"]=="T" and parent["ticks"]==self.old_args.ticks and
                    child["parent"]==self.old_args.pid and child["ticks"]==info["ticks"],
                    "retained wrapper or parent changed")
            if child["state"]=="Z":
                return child["status"]
            time.sleep(4)

    def release(self,lane,info):
        # Only after this specific wrapper exited. No signals to workers/services.
        paths=[Path(info["launch"][key]) for key in ("vision","chat")]
        for folder in paths:
            if not (folder/"released.json").exists():
                (folder/"release.request").touch(exist_ok=True)
        until=time.monotonic()+720
        while True:
            exited=True
            for service in info["services"].values():
                st=process(service["pid"])
                require(st["parent"]==self.old_args.pid and st["ticks"]==service["ticks"],"service identity")
                exited &= st["state"]=="Z"
            if exited:
                break
            require(time.monotonic()<until,"old endpoints have not exited")
            time.sleep(3)
        with self.lock:
            self.departed.add(lane)
            if self.departed==set(self.held):
                parent=retire_dispatcher(self.old_args,self.old)
                write(self.root/"retired.json",dict(pid=parent,t=time.time(),lanes=sorted(self.departed)))

    def inherit(self,lane,info):
        w=info["event"]
        uid=w["uid"]
        row=self.lookup[uid]
        run=Path(w["run"])
        launch=info["launch"]
        code=self.await_exit(info)
        write(self.root/f"retained_exit_{lane}.json",dict(uid=uid,status=code,t=time.time()))
        if code:
            retry=w["attempt"]<3 and not b.terminal_evidence(run)
            with self.lock:
                if retry:
                    self.todo.append(row)
                else:
                    self.unresolved[uid]=str(run)
                self.event(lane,"infrastructure_or_audit_error",uid=uid,retry=retry,status=code)
        else:
            record=checked(run,row,POLICY_COMMIT,Path(launch["chat"]),launch["first_call"],expected_hook=b.LATEST)
            record.update(path=str(run),gpu=lane,global_index=int(row["global_index"]),
                          category=row["target_category"],source_tag=row["failure_reason"],
                          baseline_policy_diff=int(row["policy_diff"]))
            r.terminal(run,record,row,NEW_SHA)
            write(self.root/f"retained_verified_{lane}.json",record)
            with self.lock:
                require(uid not in self.results,"repeated retained terminal")
                self.results[uid]=record
                with (self.root/"results.jsonl").open("a") as dst:
                    dst.write(json.dumps(record)+"\n")
                self.event(lane,"verified",uid=uid,steps=record["steps"],success=record["success"])
        self.release(lane,info)

    def work(self,lane):
        if lane in self.held:
            try:
                self.inherit(lane,self.held[lane])
            except Exception as exc:
                uid=self.held[lane]["event"]["uid"]
                (self.root/f"handoff_error_{lane}.log").write_text(traceback.format_exc())
                with self.lock:
                    if uid not in self.results:
                        self.unresolved[uid]=str(exc)
                    self.event(lane,"handoff_error",uid=uid,error=repr(exc))
                return
        super().work(lane)


def prepare(args):
    rows,prior,lookup,info=r.preflight([3,1,0,2])
    q=read(SOURCE/"queue.json")
    require(q["supervisor"]==SOURCE_REV and q["commit"]==POLICY_COMMIT and
            q["env"]==b.ENV and q["rows"]==rows and q["sector_sha256"]==NEW_SHA and
            q["hook"]==b.LATEST and q["policy_path"]==str(b.POLICY) and
            read(SOURCE/"carryover.json")==prior and
            read(SOURCE/"comparison_reference.json")==lookup, "different evaluation")
    out=args.out
    require(not out.exists() and out.parent==r.RUNS,"use a fresh sibling")
    snap=snapshot(args,q,rows,prior,lookup,False)
    monitor=dedicated_monitor(args,False)
    print("handoff ready",len(snap[0]),"pending",len(snap[3]),"verified",
          {k:(v["child"],v["event"]["uid"]) for k,v in snap[1].items()},flush=True)
    if args.check:
        return
    # No signal is sent to a process group, worker, or inference service.
    pid=supervisor(q,args,False)
    try:
        stop_pid(monitor)
        dedicated_monitor(args,True)
        stop_pid(pid)
        snap=snapshot(args,q,rows,prior,lookup,True)
        pending,held,attempts,complete=snap
        out.mkdir()
        previous=prior+complete
        write(out/"migration.json",dict(source=str(SOURCE),old_pid=pid,ticks=args.ticks,
              monitor=monitor,monitor_ticks=args.monitor_ticks,
              held=held,attempts=attempts,receipts={f:sha(SOURCE/f) for f in
              ("events.jsonl","progress.json","results.jsonl","queue.json")},at=time.time()))
        write(out/"carryover.json",previous)
        write(out/"comparison_reference.json",lookup)
        write(out/"queue.json",dict(q,rows=[lookup[h["event"]["uid"]] for h in held.values()]+pending,
              gpus=list(PHYSICAL),physical_gpu=PHYSICAL,previous=r.metrics(previous),
              supervisor=head(HERE),argv=sys.argv,pid=os.getpid(),started=time.time(),host=info,
              extra_cold_mib=limits(EXTRA,False,False),extra_warm_mib=limits(EXTRA,True,False),
              launch_gap_s=GAP,requested="retain_all_add_second_worker_gpu3"))
        batch=Expanded(out,args,q,prior,lookup,snap)
        supervisor(q,args,True)
        dedicated_monitor(args,True)
    except BaseException:
        # Until admission begins the old queue is the sole owner and can resume.
        try:
            if process(pid)["ticks"]==args.ticks and process(pid)["state"]=="T":
                os.kill(pid,signal.SIGCONT)
        finally:
            resume_monitor(args)
        raise
    # Never unfreeze the old queue after this boundary, even on an audit failure.
    batch.run()
    write(out/"overall_final.json",dict(**batch.cached,results=batch.prior+list(batch.results.values())))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=lambda v:Path(v).resolve())
    parser.add_argument("--pid",type=int,required=True)
    parser.add_argument("--ticks",type=int,required=True)
    parser.add_argument("--monitor",type=int,required=True)
    parser.add_argument("--monitor-ticks",type=int,required=True)
    parser.add_argument("--check",action="store_true")
    prepare(parser.parse_args())
