"""Hand over a single HM3Dv1 queue to add a second lane on GPU 3 or GPU 1.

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
NEW = "1b"
DUAL13 = {**PHYSICAL, NEW:1}
DUAL3_ROOT = r.RUNS / "ch4_hm3dv1_dual3_20261223b"
DUAL3_REV = "9fee6677371095f508db9952f2898a02497806ad"
GAP = 90
DUAL13_ROOT = r.RUNS / "ch4_hm3dv1_dual13_20261223a"
DUAL13_REV = "2d5823c9bcc3e50241fb258c76003690c5a2ac69"
PITCH_ROOT = r.RUNS / "ch4_pitch92_a8b3820_20261224a"


def lending(args):
    return getattr(args, "lend_gpu3", False)


def extending(args):
    return getattr(args, "extend_gpu1", False)


def source(args):
    if lending(args):
        return DUAL13_ROOT
    return DUAL3_ROOT if extending(args) else SOURCE


def headroom(samples, now):
    """Require two minutes of measurements before adding GPU 1's second lane."""
    window = samples[-41:]
    require(len(window) == 41 and 0 <= now-window[-1]["t"] <= 15 and
            window[-1]["t"]-window[0]["t"] >= 115 and
            all(0 < b0["t"]-a["t"] < 8 for a,b0 in zip(window,window[1:])),
            "stale or incomplete GPU 1 samples")
    free = min(x["stats"][0] for x in window)
    busy = sum(x["stats"][2] for x in window)/len(window)
    return dict(start=window[0]["t"],end=window[-1]["t"],min_free_mib=free,mean_util=busy,
                ready=free>=limits(NEW,False,False) and busy<90)


def await_headroom(args):
    """Read-only watcher until the original dispatcher is ready for a handoff."""
    require(extending(args) and args.observe.parent == r.RUNS and not args.out.exists()
            and not args.check, "waiter needs a fresh run and sample log")
    q=read(DUAL3_ROOT/"queue.json")
    supervisor(q,args,False)
    dedicated_monitor(args,False)
    recent=[]
    with args.observe.open("x") as stream:
        while True:
            state=process(args.pid)
            require(state["ticks"] == args.ticks and state["state"] in ("S","R","D")
                    and not args.out.exists(), "source has changed")
            progress=read(DUAL3_ROOT/"progress.json")
            if not progress["pending"] or progress["unresolved"]:
                print("no further safe admission",flush=True)
                return False
            output=subprocess.check_output(["nvidia-smi","-i","1",
                "--query-gpu=memory.free,memory.used,utilization.gpu,utilization.memory",
                "--format=csv,noheader,nounits"],text=True,timeout=6)
            row=dict(t=time.time(),stats=list(map(int,output.strip().split(","))))
            if recent and row["t"]-recent[-1]["t"] >= 8:
                recent=[]
            recent=(recent+[row])[-41:]
            print(json.dumps(row),file=stream,flush=True)
            if len(recent)==41:
                obs=headroom(recent,time.time())
                workers=progress["workers"]
                stable=(workers["1"]["stage"]=="running" and
                        time.time()-workers["1"]["t"]>=GAP and
                        all(workers[str(k)]["stage"] in ("waiting_resources","running") for k in PHYSICAL))
                if obs["ready"] and stable and r.ready(row["stats"][0],False,r.machine()):
                    print("admission window",obs,flush=True)
                    return True
            time.sleep(max(0,3-(time.time()-row["t"])))


def procdir(pid):
    return Path("/proc")/str(pid)


def command(pid):
    return (procdir(pid)/"cmdline").read_bytes().split(b"\0")[:-1]


def supervisor(q, args, frozen):
    pid = q["pid"]
    s = process(pid)
    if lending(args):
        m=read(DUAL13_ROOT/"migration.json")
        expected=["scripts/ch4_dual3.py",str(DUAL13_ROOT),"--extend-gpu1",
                  "--pid",str(m["old_pid"]),"--ticks",str(m["ticks"]),
                  "--monitor",str(m["monitor"]),"--monitor-ticks",str(m["monitor_ticks"]),
                  "--wait-for-gpu1","--observe",str(DUAL13_ROOT)+".gpu1.jsonl"]
        rev=DUAL13_REV
    elif extending(args):
        m = read(DUAL3_ROOT / "migration.json")
        expected = ["scripts/ch4_dual3.py", str(DUAL3_ROOT), "--pid", str(m["old_pid"]),
                    "--ticks", str(m["ticks"]), "--monitor", str(m["monitor"]),
                    "--monitor-ticks", str(m["monitor_ticks"])]
        rev = DUAL3_REV
    else:
        expected = ["scripts/ch4_remaining.py", str(SOURCE), "--gpus", "3","1","0","2"]
        rev = SOURCE_REV
    require(pid == args.pid and s["ticks"] == args.ticks and
            (s["state"] == "T" if frozen else s["state"] in ("S","R","D")) and
            command(pid) == [os.fsencode(x) for x in [b.PY, "-Bu"]+q["argv"]] and
            q["argv"] == expected and q["supervisor"] == rev and
            head((procdir(pid)/"cwd").resolve()) == rev, "source dispatcher identity/state")
    return pid


def children(pid):
    return {int(item) for f in (procdir(pid)/"task").glob("*/children")
            for item in f.read_text().split()}


def dedicated_monitor(args, stopped):
    # tmux automatically sends SIGCONT to a stopped pane leader. This is the
    # dedicated, detached, log-to-file session created for the source batch only.
    pid=args.monitor
    name="ch4dual3b" if extending(args) else "ch4rem1908a"
    if lending(args):name="ch4dual13a"
    st=process(pid)
    require(st["ticks"]==args.monitor_ticks and st["parent"]==1 and
            st["state"] in (("T",) if stopped else ("R","S")) and
            (procdir(pid)/"exe").resolve()==Path("/usr/bin/tmux") and
            process(args.pid)["parent"]==pid and children(pid)=={args.pid} and
            all((procdir(args.pid)/"fd"/str(fd)).resolve()==Path(str(source(args))+".supervisor.log")
                for fd in (1,2)),"not the sole log-to-file session")
    if not stopped:
        def tmux(*cmd):
            return subprocess.check_output(["tmux","-L",name,*cmd],text=True,timeout=5).strip()
        require(tmux("list-panes","-a","-F","#{pid} #{session_name} #{pane_pid}")==
                f"{pid} {name} {args.pid}" and not tmux("list-clients","-F","#{client_pid}"),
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


def partition(rows, events, results, status, dual=False, lend=False):
    by_id = {row["episode_uid"]:row for row in rows}
    require(len(rows) == len(by_id), "nonunique roster")
    pending, active, done, attempts = replay(list(by_id),events)
    require({s["uid"] for s in results} == done and len(done) == len(results) == status["verified"]
            and len(pending) == status["pending"] and not status["unresolved"] and pending,
            "inconsistent progress")
    lanes = set(DUAL13) if lend else set(PHYSICAL) if dual else {0,1,2,3}
    for lane in lanes:
        w = status["workers"][str(lane)]
        if dual or lend:
            require(w["physical_gpu"] == DUAL13[lane] and w["gpu"] == lane, "physical GPU mismatch")
        if lane in active:
            require(w["stage"] == "running" and w["uid"] == active[lane]
                    and w["attempt"] == attempts[w["uid"]], "inflight mismatch")
        else:
            require(w["stage"] == "waiting_resources", "transition in progress")
    if lend:
        require({3,EXTRA}<=set(active)<=lanes,"both existing GPU 3 workers must be live")
    else:
        require((1 if dual else 3) in active and set(active) <= lanes, "expected primary must be running")
    return [by_id[u] for u in pending], active, attempts


def lineage(rows, prior, lookup):
    """Verify the sealed first batch and reconstruct the second batch's exact roster."""
    m = read(DUAL3_ROOT/"migration.json")
    first = read(SOURCE/"queue.json")
    old = lines(SOURCE/"results.jsonl")
    require(m["source"] == str(SOURCE) and m["old_pid"] == first["pid"] ==
            read(DUAL3_ROOT/"retired.json")["pid"] and first["supervisor"] == SOURCE_REV and
            first["rows"] == rows and read(SOURCE/"carryover.json") == prior and
            all(sha(SOURCE/k) == m["receipts"][k] for k in
                ("queue.json","progress.json","events.jsonl","results.jsonl")), "predecessor changed")
    pending, active, attempts = partition(rows, lines(SOURCE/"events.jsonl"), old, read(SOURCE/"progress.json"))
    held = m["held"]
    require({str(k):v for k,v in active.items()} == {k:h["event"]["uid"] for k,h in held.items()}
            and attempts == m["attempts"], "inherited roster changed")
    for rec in old:
        run = Path(rec["path"])
        require(run.is_relative_to(SOURCE/"episodes") and read(run.parent/"verified.json")==rec,
                "missing first receipt")
        r.terminal(run,rec,lookup[rec["uid"]],NEW_SHA)
    return [lookup[x["event"]["uid"]] for x in held.values()]+pending, prior+old


def dual13_lineage(rows,prior,lookup):
    rows,prior=lineage(rows,prior,lookup)
    m=read(DUAL13_ROOT/"migration.json")
    old=read(DUAL3_ROOT/"queue.json")
    received=lines(DUAL3_ROOT/"results.jsonl")
    require(m["source"]==str(DUAL3_ROOT) and m["old_pid"]==old["pid"]==
            read(DUAL13_ROOT/"retired.json")["pid"] and old["supervisor"]==DUAL3_REV and
            old["rows"]==rows and read(DUAL3_ROOT/"carryover.json")==prior and
            all(sha(DUAL3_ROOT/k)==m["receipts"][k] for k in
                ("queue.json","progress.json","events.jsonl","results.jsonl")),"dual3 lineage")
    pending,active,attempts=partition(rows,lines(DUAL3_ROOT/"events.jsonl"),received,
                                     read(DUAL3_ROOT/"progress.json"),True)
    inherited=read(DUAL3_ROOT/"migration.json")
    for row in pending:
        uid=row["episode_uid"]
        if uid in inherited["attempts"]:
            require(uid not in attempts,"ambiguous attempt")
            attempts[uid]=inherited["attempts"][uid]
    require({str(k):v for k,v in active.items()}=={k:x["event"]["uid"] for k,x in m["held"].items()}
            and attempts==m["attempts"],"inherited dispatch history")
    retained={h["event"]["uid"]:k for k,h in inherited["held"].items()}
    for rec in received:
        p=Path(rec["path"])
        uid=rec["uid"]
        if uid in retained:
            require(read(DUAL3_ROOT/("retained_verified_"+retained[uid]+".json"))==rec,"retained history")
        else:
            require(p.is_relative_to(DUAL3_ROOT/"episodes") and read(p.parent/"verified.json")==rec,"history")
        r.terminal(p,rec,lookup[uid],NEW_SHA)
    return [lookup[h["event"]["uid"]] for h in m["held"].values()]+pending,prior+received


def snapshot(args, q, rows, prior, lookup, frozen):
    pid = supervisor(q,args,frozen)
    src = source(args)
    status = read(src/"progress.json")
    results = lines(src/"results.jsonl")
    pending, active, attempts = partition(rows,lines(src/"events.jsonl"),results,status,extending(args),lending(args))
    inherited = {}
    older = {}
    if extending(args) or lending(args):
        m = read(src/"migration.json")
        inherited = {h["event"]["uid"]:(k,h["event"]["run"]) for k,h in m["held"].items()}
        older = m["attempts"]
        require(set(inherited) <= {x["uid"] for x in results}, "older handoff not finished")
    require(status["overall"] == r.compare(prior+results,lookup), "incorrect accumulated metrics")
    for rec in results:
        run = Path(rec["path"])
        if rec["uid"] in inherited:
            key, path = inherited[rec["uid"]]
            require(str(run)==path and read(src/f"retained_verified_{key}.json")==rec, "retained receipt")
        else:
            require(run.is_relative_to(src/"episodes") and read(run.parent/"verified.json")==rec,
                    "missing completed receipt")
        r.terminal(run,rec,lookup[rec["uid"]],NEW_SHA)
    # A previously interrupted, nonterminal attempt can only occur once at the
    # back of the queue. Never retry a recorded STOP, timeout or ambiguous exit.
    paths = set()
    for uid,count in attempts.items():
        if uid in inherited:
            require(count == 1, "inherited episode repeated")
            continue
        folder = src/"episodes"/Path(lookup[uid]["spec"]).stem
        for i in range(1,count+1):
            path = folder/f"attempt_{i:02d}"
            paths.add(path)
            require(read(path/"launch.json")["uid"]==uid,"attempt identity")
            if (i < count or uid not in active.values()) and not (path/"verified.json").exists():
                require((path/"failure.log").is_file() and not b.terminal_evidence(path/"run"),
                        "unresolved old terminal")
    require(paths == set((src/"episodes").glob("*/attempt_*")),"unstable dispatch")
    # Preserve the attempt number of any failed, nonterminal trial still queued
    # at the tail. Its earlier attempt lives in the first worktree.
    for row in pending:
        uid = row["episode_uid"]
        if uid in older:
            require(uid not in attempts and 0 < older[uid] < 3, "ambiguous earlier retry")
            for n in range(1, older[uid]+1):
                loc = SOURCE/"episodes"/Path(row["spec"]).stem/f"attempt_{n:02d}"
                if lending(args):
                    prev=DUAL3_ROOT/"episodes"/Path(row["spec"]).stem/f"attempt_{n:02d}"
                    require(loc.exists()!=prev.exists(),"ambiguous retry provenance")
                    if prev.exists():loc=prev
                require(read(loc/"launch.json")["uid"] == uid and (loc/"failure.log").is_file()
                        and not (loc/"verified.json").exists() and not b.terminal_evidence(loc/"run"),
                        "prior terminal or ambiguous retry")
            attempts[uid] = older[uid]
    held = {}
    supervised = set()
    for lane,uid in active.items():
        w = status["workers"][str(lane)]
        row = lookup[uid]
        gpu = DUAL13[lane]
        loc = src/"episodes"/Path(row["spec"]).stem/f"attempt_{w['attempt']:02d}"
        require(loc/"run"==Path(w["run"]) and not (loc/"exit.json").exists(),"active path")
        launch = read(loc/"launch.json")
        child = read(loc/"pid.json")["pid"]
        state = process(child)
        require(launch["commit"]==POLICY_COMMIT and launch["uid"]==uid and
                launch["gpu"]==gpu and launch["cmd"][-1]==b.LATEST and
                launch["cmd"][launch["cmd"].index("--gpu")+1]==str(gpu) and
                str(loc/"run") in launch["cmd"] and str(b.check_spec(row)) in launch["cmd"] and
                state["parent"]==pid and state["state"] not in ("Z","T") and
                command(child)==[os.fsencode(x) for x in launch["cmd"]], "worker identity changed")
        service_dir = Path(launch["chat"]).parent
        require(service_dir.parent == src/"services" and service_dir.name.startswith(f"gpu{gpu}_")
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
        super().__init__(root,DUAL13[lane])
        self.lane=lane

    def vision_base(self):
        if self.lane == NEW:
            return b.pair_port(range(15000,17997,3))
        if self.lane == EXTRA:
            return b.pair_port(range(30000,32697,3))
        return super().vision_base()


def limits(lane, warm, degraded):
    if lane not in (EXTRA, NEW):
        return r.LIMITS["warm_mib" if warm else "cold_mib"]
    return ((12 if warm else 18) + (4 if degraded else 0))*1024


class Expanded(r.Remaining):
    slot_type = DualLane

    def __init__(self, root, args, q, prior, lookup, snap):
        pending, self.held, attempts, complete = snap
        self.old_args,self.old = args,q
        lanes = DUAL13 if extending(args) or lending(args) else PHYSICAL
        self.admission = {g:threading.Lock() for g in (1,3)}
        self.departed = set()
        self.last_start = {1:0.,3:0.}
        self.degraded = set()
        self.lent = None
        if lending(args):
            self.degraded.update(e["physical_gpu"] for e in lines(source(args)/"events.jsonl")
                                 if e["stage"]=="infrastructure_or_audit_error")
        self.shifted = len(complete)
        # Keep inherited wrappers outside the dispatchable deque at all times.
        super().__init__(root,pending,list(lanes),prior+complete,lookup)
        self.total += len(self.held)
        self.prior_attempts = attempts
        for lane,info in self.held.items():
            w = info["event"]
            gpu = DUAL13[lane]
            if gpu in self.last_start:
                age = max(0., time.time()-info.get("launch",{}).get("t",w["t"]))
                self.last_start[gpu] = max(self.last_start[gpu], time.monotonic()-age)
            self.event(lane,"running",uid=w["uid"],attempt=w["attempt"],run=w["run"],
                       inherited=True,original_start=w["t"],child=info["child"])
        require(self.total+self.previous["verified"]==2000,"coverage mismatch")

    def event(self,gpu,stage,**fields):
        if gpu in DUAL13:
            fields["physical_gpu"]=DUAL13[gpu]
            if stage=="infrastructure_or_audit_error":
                self.degraded.add(DUAL13[gpu])
        return super().event(gpu,stage,**fields)

    def extra_status(self,rows,stage):
        status=super().extra_status(rows,stage)
        if stage in ("prepared","verified"):
            status["since_92"]=r.compare(self.prior[92:]+rows,self.lookup)
        return status

    def resources(self,slot,free):
        if lending(self.old_args) and slot.gpu==3 and self.lent==slot.lane:
            return False
        ok=super().resources(slot,free)
        if not ok:
            return False
        if slot.lane in (EXTRA,NEW) and free<limits(slot.lane,bool(slot.procs),slot.gpu in self.degraded):
            if slot.procs:
                slot.stop()
            return False
        return True

    def admit(self,slot):
        gpu=slot.gpu
        if gpu!=3 and not (gpu==1 and NEW in self.gpus):
            return super().admit(slot)
        # Serialize allocation, including a grace period for the first Habitat step.
        with self.admission[gpu]:
            if time.monotonic()-self.last_start[gpu] >= GAP and self.resources(slot,b.services.free(gpu)):
                slot.ready()
                free=b.services.free(gpu)
                if free>=limits(slot.lane,True,gpu in self.degraded) and r.ready(free,True,r.machine()):
                    self.last_start[gpu]=time.monotonic()
                    return True
            with self.lock:
                self.event(slot.lane,"waiting_after_service_start",free_mib=b.services.free(gpu))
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
            if lending(self.old_args) and DUAL13[lane]==3:
                self.offer_slot(lane,info["event"]["uid"])
            if self.departed==set(self.held):
                parent=retire_dispatcher(self.old_args,self.old)
                write(self.root/"retired.json",dict(pid=parent,t=time.time(),lanes=sorted(self.departed,key=str)))

    def offer_slot(self,lane,uid):
        # Holding self.lock. The wrapper and both private services have exited.
        if self.lent is not None or uid not in self.results:return
        rec=self.results[uid]
        require(DUAL13[lane]==rec['gpu']==3 and lane in self.departed,"premature transfer")
        require(read(self.root/f"retained_verified_{lane}.json")==rec,"missing receipt")
        self.lent=lane
        self.event(lane,"released_to_pitch",uid=uid,steps=rec["steps"],success=rec["success"])
        token=self.root/"released_gpu3.json"
        write(token.with_suffix(".tmp"),dict(lane=lane,uid=uid,t=time.time(),
              receipt=sha(self.root/f"retained_verified_{lane}.json"),target=str(PITCH_ROOT)))
        token.with_suffix(".tmp").rename(token)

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
            record.update(path=str(run),gpu=DUAL13[lane],global_index=int(row["global_index"]),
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
        if lending(self.old_args) and self.lent==lane:return
        super().work(lane)


def prepare(args):
    rows,prior,lookup,info=r.preflight([3,1,0,2])
    src = source(args)
    q=read(src/"queue.json")
    if lending(args):
        require(not extending(args) and not args.wait_for_gpu1,"incompatible handoff")
        rows, prior = dual13_lineage(rows,prior,lookup)
        require(q["gpus"]==list(DUAL13) and q["physical_gpu"]=={str(k):v for k,v in DUAL13.items()}
                and q["side_unknown_fraction"]==.005 and q["per_band_max_unknown"]==76
                and q["hook_sha256"]==b.LATEST_SHA,"incompatible dual13 source")
        require(read(PITCH_ROOT/"progress.json")["total"]==92 and
                not (PITCH_ROOT/"final.json").exists(),"no active pitch cohort")
    elif extending(args):
        rows, prior = lineage(rows,prior,lookup)
        require(q["gpus"] == list(PHYSICAL) and q["physical_gpu"] == {str(k):v for k,v in PHYSICAL.items()}
                and q["side_unknown_fraction"] == .005 and q["per_band_max_unknown"] == 76
                and q["hook_sha256"] == b.LATEST_SHA, "incompatible dual3 queue")
    lanes = DUAL13 if extending(args) or lending(args) else PHYSICAL
    require(q["commit"]==POLICY_COMMIT and
            q["env"]==b.ENV and q["rows"]==rows and q["sector_sha256"]==NEW_SHA and
            q["hook"]==b.LATEST and q["policy_path"]==str(b.POLICY) and
            read(src/"carryover.json")==prior and
            read(src/"comparison_reference.json")==lookup, "different evaluation")
    out=args.out
    require(not out.exists() and out.parent==r.RUNS,"use a fresh sibling")
    snap=snapshot(args,q,rows,prior,lookup,False)
    monitor=dedicated_monitor(args,False)
    print("handoff ready",len(snap[0]),"pending",len(snap[3]),"verified",
          {k:(v["child"],v["event"]["uid"]) for k,v in snap[1].items()},flush=True)
    if args.check:
        return
    if extending(args):
        sample_bytes = args.observe.read_bytes().split(b"\n")[:-1]
        obs = headroom([json.loads(x) for x in sample_bytes[-41:] if b'"stats"' in x],time.time())
        print("GPU 1 admission",obs,flush=True)
        info["gpu1_admission"]=dict(obs,samples=str(args.observe))
        require(obs["ready"] and info["gdino"] and r.ready(b.services.free(1),False,r.machine())
                and b.services.free(1)>=limits(NEW,False,False), "GPU1 no longer available")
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
        write(out/"migration.json",dict(source=str(src),old_pid=pid,ticks=args.ticks,
              monitor=monitor,monitor_ticks=args.monitor_ticks,
              held=held,attempts=attempts,receipts={f:sha(src/f) for f in
              ("events.jsonl","progress.json","results.jsonl","queue.json")},at=time.time()))
        write(out/"carryover.json",previous)
        write(out/"comparison_reference.json",lookup)
        write(out/"queue.json",dict(q,rows=[lookup[h["event"]["uid"]] for h in held.values()]+pending,
              gpus=list(lanes),physical_gpu=lanes,previous=r.metrics(previous),
              supervisor=head(HERE),argv=sys.argv,pid=os.getpid(),started=time.time(),host=info,
              extra_cold_mib=limits(EXTRA,False,False),extra_warm_mib=limits(EXTRA,True,False),
              launch_gap_s=GAP,requested="finish_both_lend_first_released_gpu3_to_pitch92" if lending(args)
              else "retain_all_add_second_worker_gpu1" if extending(args)
              else "retain_all_add_second_worker_gpu3"))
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
    parser.add_argument("--lend-gpu3",action="store_true",help="Give the first verified GPU 3 vacancy to pitch92")
    parser.add_argument("--extend-gpu1", action="store_true",help="keep dual GPU3 and enable GPU1 lane 1b")
    parser.add_argument("--observe",type=Path,help="GPU1 three-second samples (JSONL)")
    parser.add_argument("--wait-for-gpu1",action="store_true",help="monitor before preflight, without pausing the source")
    opts=parser.parse_args()
    if not opts.wait_for_gpu1 or await_headroom(opts):
        prepare(opts)
