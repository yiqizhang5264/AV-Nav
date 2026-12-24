"""Drain only the frozen 1908 queue and continue from reset with the pinned review guard.

No new policy is admitted until ALL retained attempts have finished. Diagnostic
runs are checked as a harness test only. They never participate in carry-over.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import threading
import time

import ch4_dual3 as d
import ch4_live92 as b
import ch4_live92_metrics as metrics
import ch4_remaining as rem
from ch4_continue_side import HERE, POLICY_COMMIT, NEW_SHA, process
from ch4_live92 import head, sha, read, write, require
from ch4_move_lane import checked, lines, replay, HARNESS_SHA

SOURCE = rem.RUNS / "ch4_hm3dv1_lend3_20261224a"
BOUNDARY = rem.RUNS / "ch4_guard1908_boundary_20261225a.json"
SOURCE_REV = "f692dca470607906f71524d26b152544031b4451"
GUARD = "861a8f8fbe95924bfb9bc8e70ebc32dc678601ec"
POLICY = rem.RUNS / "worktrees/ch4-guard8-861a8f8"
CHECKS = rem.RUNS / "ch4_guard8_861a8f8_20261224a"
LANES = {0: 0, 1: 1, 3: 3, 2: 2, "1b": 1}
HASHES = {
    "ch4_review_guard.py": metrics.GUARD_SHA,
    "ch4_native_guard.py": "f556fc70e2d2890aee8f15548398e4c528d6e15b1eb26f084f908419795a1eeb",
    "ch4_object_memory.py": "56e7706f122bcab6e0ae97c36f65d87951e9b88443ef792c55f817b896ef0d85",
    "ch4_sector_live.py": "aedd934733228fa28a831cffe5f26b800b0006930f32db69daea441548d8437d",
    "ch4_key_view.py": "be6b2637f4d71c680d5504e0f9cc07ab1206e5b47a15941dc2666580b61239aa",
}


def partition(rows, prior, records, events, older):
    ids = [v["episode_uid"] for v in rows]
    pending, active, done, attempts = replay(ids, events)
    complete = {v["uid"] for v in prior}
    require(len(complete) == len(prior) and not complete.intersection(ids), "overlap with prior")
    require(done == {v["uid"] for v in records} and len(done) == len(records), "terminal mismatch")
    carry = {}
    for uid in pending:
        count = older.get(uid, 0) + attempts.get(uid, 0)
        require(0 <= count < 3, "retry exhausted")
        if count:
            carry[uid] = count
    return pending, active, carry


def totals(prior, fresh, lookup):
    combined = prior + fresh
    return dict(overall=rem.compare(combined, lookup),
                since_92=rem.compare(combined[92:], lookup),
                new_only=rem.compare(fresh, lookup))


def owner(meta):
    pid, monitor = meta["pid"], meta["monitor"]
    q = read(SOURCE / "queue.json")
    require(meta["source"] == str(SOURCE) and q["pid"] == pid and q["supervisor"] == SOURCE_REV
            and q["argv"][:3] == ["scripts/ch4_dual3.py", str(SOURCE), "--lend-gpu3"]
            and head((Path("/proc")/str(pid)/"cwd").resolve()) == SOURCE_REV
            and d.command(pid) == [os.fsencode(a) for a in [b.PY,"-Bu"] + q["argv"]],
            "dispatcher changed")
    for process_id, parent in ((pid, monitor), (monitor, 1)):
        st = process(process_id)
        require(st["ticks"] == meta["ticks"] and st["state"] == "T" and st["parent"] == parent,
                "source not frozen or changed identity")
    require(d.children(monitor) == {pid} and d.command(monitor)[:3] == [b"tmux", b"-L", b"ch4lend3a"],
            "not the private source monitor")
    ids = set()
    for info in meta["held"].values():
        child = info["child"]
        launch = info["launch"]
        require(Path(launch["chat"]).parent.parent == SOURCE/"services" and
                Path(launch["vision"]).parent == Path(launch["chat"]).parent and
                read(Path(info["event"]["run"]).parent/"launch.json") == launch,
                "private service folder")
        for name, item in dict(info["services"], episode=dict(pid=child,ticks=info["ticks"])).items():
            k = item["pid"]
            st = process(k)
            require(k not in ids and st["parent"] == pid and st["ticks"] == item["ticks"], "child identity")
            if st["state"] != "Z":
                if name == "episode":
                    require(d.command(k) == [os.fsencode(v) for v in launch["cmd"]], "wrapper identity")
                else:
                    require(os.fsencode(launch["chat" if name=="qwen" else "vision"]) in d.command(k),
                            "service identity")
            ids.add(k)
    require(d.children(pid) == ids, "unexpected dispatcher children")
    return pid


def guard_collect(run, row, commit, chat, first, *, expected_hook):
    require(expected_hook == metrics.GUARD and commit == GUARD, "policy revision")
    rec = metrics.collect(run, row, commit, chat, first, expected_hook=expected_hook)
    src = read(run/"birth.json")["sources"]
    require(all(src.get(k) == v for k,v in HASHES.items()), "policy source digest")
    events = lines(run/"active/events.jsonl")
    obs = [x["t"] for x in events if x["event"] == "review_yolo"]
    require(obs == list(range(rec["steps"])), "review guard not active")
    outcome = read(run/"outcome.json")
    scores = outcome["metrics"]["metrics"]
    require(outcome["identity"] == rec["uid"] and scores["success"] == rec["success"]
            and scores["spl"] == rec["spl"] and outcome["metrics"]["failure_reason"] == rec["reason"],
            "terminal metrics mismatch")
    count = Counter(x["event"] for x in events)
    return dict(rec, policy_commit=commit, side_unknown_fraction=.005,
                sector_sha256=HASHES["ch4_sector_live.py"], guard=count["native_guard"],
                rejections=count["object_rejected"], review_yolo=len(obs))


def preflight(meta):
    owner(meta)
    require(all(sha(SOURCE/k) == v for k,v in meta["receipts"].items()), "source modified")
    require(head(POLICY) == GUARD and not sp.check_output(["git","-C",str(POLICY),"status","--porcelain"])
            and all(sha(POLICY/"scripts"/k) == v for k,v in HASHES.items()), "dirty or wrong guard checkout")
    require(sha(b.HARNESS/"services.py") == HARNESS_SHA, "service launcher changed")
    sys.path.insert(0, str(b.HARNESS))
    _, first, lookup, info = rem.preflight([0,1,2,3])
    q, status = read(SOURCE/"queue.json"), read(SOURCE/"progress.json")
    prior = read(SOURCE/"carryover.json")
    records = lines(SOURCE/"results.jsonl")
    require(q["commit"] == POLICY_COMMIT and q["hook"] == b.LATEST and q["env"] == b.ENV
            and q["sector_sha256"] == NEW_SHA and q["side_unknown_fraction"] == .005
            and read(SOURCE/"comparison_reference.json") == lookup
            and prior[:92] == first and not status["unresolved"], "changed baseline or policy")
    require(all(lookup[x["episode_uid"]] == x for x in q["rows"]) and
            len(q["rows"])+len(prior) == len(lookup) == 2000, "coverage or identity")
    pending, active, carry = partition(q["rows"], prior, records, lines(SOURCE/"events.jsonl"),
                                        read(SOURCE/"migration.json")["attempts"])
    require({str(k):v for k,v in active.items()} ==
            {k:v["event"]["uid"] for k,v in meta["held"].items()}
            and status["pending"] == len(pending) and len(records) == status["verified"]
            and status["overall"] == rem.compare(prior+records,lookup), "boundary mismatch")
    for rec in prior[92:] + records:
        rem.terminal(Path(rec["path"]), rec, lookup[rec["uid"]], NEW_SHA)
    for uid, count in carry.items():
        for n in range(1, count+1):
            paths = [f/"episodes"/Path(lookup[uid]["spec"]).stem/f"attempt_{n:02d}"
                     for f in (d.SOURCE, d.DUAL3_ROOT, d.DUAL13_ROOT, SOURCE)]
            loc, = [p for p in paths if p.is_dir()]
            require(read(loc/"launch.json")["uid"] == uid and (loc/"failure.log").is_file()
                    and not (loc/"verified.json").exists() and not b.terminal_evidence(loc/"run"),
                    "unsafe prior retry")
    smoke = 0
    for f in sorted(CHECKS.glob("episodes/*/result.json")):
        example = read(f)
        run = Path(example["path"])
        cmd = read(run.parent/"launch.json")["cmd"]
        chat = Path(cmd[cmd.index("--services")+1])
        x = guard_collect(run, lookup[example["uid"]], GUARD, chat, 1, expected_hook=metrics.GUARD)
        require(x["action_sha256"] == example["action_sha256"], "guard harness test")
        smoke += 1
    require(smoke > 0, "missing guard receipts")
    print("Verified existing guard trajectories (excluded):",smoke,"pending:",len(pending),
          "prior:",len(prior+records),"in flight:",active,"retries:",carry,flush=True)
    return prior+records, pending, carry, lookup, info

def drain(out, meta, prior, pending, carry, lookup):
    # Only the old launcher and its private monitor are frozen. The episode
    # wrappers run to completion; their statuses remain available in /proc.
    held = dict(meta["held"])
    finished = {}
    while held:
        report = {}
        for lane, task in list(held.items()):
            event = task["event"]
            uid = event["uid"]
            run = Path(event["run"])
            state = process(task["child"])
            require(state["parent"] == meta["pid"] and state["ticks"] == task["ticks"], "wrapper changed")
            if state["state"] != "Z":
                trace = run/"prefix.jsonl"
                report[lane] = dict(uid=uid, steps=len(trace.read_bytes().splitlines()) if trace.exists() else 0,
                                    run=str(run), physical_gpu=event["physical_gpu"])
                continue
            launch = task["launch"]
            row = lookup[uid]
            require(launch["commit"] == POLICY_COMMIT and launch["uid"] == uid
                    and launch["gpu"] == event["physical_gpu"], "source launch")
            write(out/f"retained_exit_{lane}.json",dict(uid=uid,t=time.time(),status=state["status"]))
            if state["status"] == 0:
                rec = checked(run,row,POLICY_COMMIT,Path(launch["chat"]),
                              launch["first_call"],expected_hook=b.LATEST)
                rec.update(path=str(run),gpu=launch["gpu"],global_index=int(row["global_index"]),
                           category=row["target_category"],source_tag=row["failure_reason"],
                           baseline_policy_diff=int(row["policy_diff"]))
                rem.terminal(run,rec,row,NEW_SHA)
                write(out/f"retained_verified_{lane}.json",rec)
                prior.append(rec)
                finished[lane] = uid
                print("natural terminal",uid,rec["steps"],rec["success"],flush=True)
            else:
                require(not b.terminal_evidence(run) and event["attempt"] < 3, "ambiguous terminal "+uid)
                carry[uid] = event["attempt"]
                pending.append(uid)
                print("nonterminal error",uid,state["status"],flush=True)
            # End just this episode's private, unused services via their own protocol.
            for key in ("vision","chat"):
                folder = Path(launch[key])
                if not (folder/"released.json").exists():
                    (folder/"release.request").touch(exist_ok=True)
            del held[lane]
        current = totals(prior, [], lookup)
        tmp = out/"draining.tmp"
        write(tmp, dict(stage="waiting_for_all_old_episodes" if held else "waiting_for_service_release",
                        updated=time.time(),workers=report,verified_old=finished,pending=len(pending),
                        overall_verified=len(prior),overall_total=len(lookup),**current))
        tmp.replace(out/"progress.json")
        if held:
            time.sleep(8)
    require(set(pending)=={q["episode_uid"] for q in rem.select(list(lookup.values()),prior)}
            and len(pending)+len(prior)==len(lookup), "not an exact partition")
    while any(process(pid)["state"]!="Z" for pid in d.children(meta["pid"])):
        time.sleep(3)
    return finished


def retire(meta):
    pid = owner(meta)
    require(all(process(child)["state"]=="Z" for child in d.children(pid)), "active old workers")
    # Only the exact stopped dispatcher is retired. Never signal any group,
    # service, worker or other tmux session.
    os.kill(pid,signal.SIGTERM)
    os.kill(pid,signal.SIGCONT)
    for _ in range(200):
        if process(pid)["state"]=="Z":
            st=process(meta["monitor"])
            require(st["ticks"]==meta["ticks"] and st["state"]=="T", "monitor identity")
            os.kill(meta["monitor"],signal.SIGCONT)
            return
        time.sleep(.1)
    raise TimeoutError("dispatcher did not retire")


class GuardLane(d.DualLane):
    def __init__(self,root,lane):
        super().__init__(root,lane)
        self.env["CH4_OA_GPU"] = str(self.gpu)

    def attempt(self,row,dst):
        # b.Slot invokes guard_collect before accepting the terminal receipt.
        return b.Slot.attempt(self,row,dst)


class GuardBatch(rem.Remaining):
    slot_type = GuardLane

    def __init__(self,root,rows,prior,lookup,carry,degraded):
        self.degraded = degraded
        self.admission = threading.Lock()
        self.last_one = 0.
        super().__init__(root,rows,list(LANES),prior,lookup)
        self.prior_attempts = carry

    def event(self,gpu,stage,**fields):
        if gpu in LANES:
            fields["physical_gpu"]=LANES[gpu]
            if stage=="infrastructure_or_audit_error":
                self.degraded.add(LANES[gpu])
        return super().event(gpu,stage,**fields)

    def resources(self,slot,free):
        if not super().resources(slot,free):
            return False
        if free < d.limits(slot.lane, bool(slot.procs), slot.gpu in self.degraded):
            if slot.procs:
                slot.stop()
            return False
        return True

    def admit(self,slot):
        if slot.gpu != 1:
            return super().admit(slot)
        with self.admission:
            if time.monotonic()-self.last_one>=d.GAP and self.resources(slot,b.services.free(1)):
                slot.ready()
                free = b.services.free(1)
                if rem.ready(free,True,rem.machine()) and free>=d.limits(slot.lane,True,1 in self.degraded):
                    self.last_one=time.monotonic()
                    return True
            with self.lock:
                self.event(slot.lane,"waiting_after_service_start",free_mib=b.services.free(1))
            return False

    def extra_status(self,rows,stage):
        # All rolling means use per-episode SPL sums, not means of batch means.
        recompute = self.cached is None or stage=="verified"
        status=super().extra_status(rows,stage)
        if recompute:
            status.update(since_92=rem.compare(self.prior[92:]+rows,self.lookup),
                          by_policy={POLICY_COMMIT:rem.compare(self.prior,self.lookup),
                                     GUARD:status["new_only"]},
                          policy_commit=GUARD,hook=metrics.GUARD,stage="guard_evaluation")
        return status


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=lambda v: Path(v).resolve())
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=args.out
    require(out.parent==rem.RUNS and out.name.startswith("ch4_hm3dv1_guard_") and
            not out.exists(), "new run required")
    import fcntl
    with BOUNDARY.open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meta=read(BOUNDARY)
        prior,pending,carry,lookup,info=preflight(meta)
        if args.check:
            return
        out.mkdir()
        write(out/"migration.json",dict(**meta, supervisor=head(HERE),new_policy=GUARD,
                                       new_hook=metrics.GUARD, boundary_sha=sha(BOUNDARY),
                                       original_pending=pending, initial_attempts=carry))
        held=drain(out,meta,prior,pending,carry,lookup)
        require(all(sha(SOURCE/k)==v for k,v in meta["receipts"].items()), "source changed")
        rows=[lookup[uid] for uid in pending]
        write(out/"carryover.json",prior)
        write(out/"comparison_reference.json",lookup)
        write(out/"queue.json",dict(rows=rows,previous=rem.metrics(prior),prior_attempts=carry,
                pid=os.getpid(),argv=sys.argv,supervisor=head(HERE),commit=GUARD,hook=metrics.GUARD,
                hook_sha256=metrics.GUARD_SHA,sector_sha256=HASHES["ch4_sector_live.py"],
                policy_path=str(POLICY),policy_sources=HASHES,env=b.ENV,voxel_m=.15,
                env_per_lane={str(k):dict(CH4_OA_GPU=str(g),CUDA_VISIBLE_DEVICES=str(g)) for k,g in LANES.items()},
                started=time.time(),gpus=list(LANES),physical_gpu=LANES,side_unknown_fraction=.005,
                per_band_max_unknown=76,retained=held,source=str(SOURCE),limits=rem.LIMITS,
                sources={str(k):v for k,v in rem.FILES.items()},host=info,registry=read(rem.REG)["queue_sha"]))
        retire(meta)
        write(out/"retired.json",dict(pid=meta["pid"],t=time.time(),completed=held))
        b.COMMIT,b.HOOK,b.POLICY,b.collect=GUARD,metrics.GUARD,POLICY,guard_collect
        degraded={e["physical_gpu"] for run in (SOURCE,d.DUAL13_ROOT) for e in lines(run/"events.jsonl")
                  if e["stage"]=="infrastructure_or_audit_error"}
        batch=GuardBatch(out,rows,prior,lookup,carry,degraded)
        batch.run()
        write(out/"overall_final.json",dict(**batch.cached,results=prior+list(batch.results.values())))


if __name__=="__main__":
    main()
