"""Run only the unused HM3Dv1 episodes. Historical labels never enter the policy."""
import argparse
import csv
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import ch4_live92 as b
from ch4_live92 import require, read, write, head, sha
from ch4_continue_side import HERE, NEW_SHA, OLD_SHA, POLICY_COMMIT, FILE
from ch4_move_lane import checked, lines
from ch4_ready_inventory import check_server

RUNS = b.AV / "runs"
REG = b.SPECS.parent / "registry.json"
MASTER = b.AV.parent / "BeliefMapNav-repro/beliefmapnav_failure_research/data/episode_master_index.csv"
A = RUNS / "ch4_reconcile92_20261220a"
B = RUNS / "ch4_reconcile92_side005_20261220a"
C = RUNS / "ch4_reconcile92_side005_gpu13_20261221a"
FILES = {
    REG: "abce80ddc3870cea5ed111b7c2b959bb5ed2bf3e445b6a3e6ac9b9019c13170a",
    MASTER: "e64d62bb73ea504380fa39559595130850f6de70e2420a2172d191627a88dc19",
    A/"results.jsonl": "efc66e8252538a3f4632dc497a963945a4760e254a4b6dff9b13fbbbbeb1c3be",
    B/"boundary_verified.json": "e4ab590b6d5b3254ca54d6911c6b1f1e654a7b5ffad11d97c631315af8e74120",
    B/"results.jsonl": "92d7d5f8ccc38820fbf661b23ba392aa24cb7ada3044314434fb1b06bf5bef94",
    C/"results.jsonl": "669449eac5b19faef0f3a6633b19b0de0f8abbf83ebcbdf6e3b00acd2689b27d",
}
LIMITS = dict(cold_mib=16384, warm_mib=10240, disk_gib=160, ram_gib=56, load_1m=112)
KEYS = ("episode_uid", "global_index", "target_category", "failure_reason", "dataset_row_sha256",
        "policy_sha256", "active_policy_sha256", "spec_sha256", "shard_sha256", "canonical_sha256")


def select(rows, prior):
    ids = [r["episode_uid"] for r in rows]
    done = {r["uid"] for r in prior}
    require(len(ids) == len(set(ids)) == len({int(r["global_index"]) for r in rows}), "roster duplicates")
    require(len(done) == len(prior) and done <= set(ids), "invalid or repeated carry-over")
    return [r for r in rows if r["episode_uid"] not in done]


def metrics(results):
    n = len(results)
    require(len({r["uid"] for r in results}) == n, "duplicate terminal")
    require(all(r["success"] in (0, 1) and 0 <= r["spl"] <= r["success"] for r in results), "bad metric")
    wins = sum(r["success"] for r in results)
    total = math.fsum(r["spl"] for r in results)
    return dict(verified=n, success=wins, failed=n-wins, sr=wins/n if n else None,
                spl_sum=total, spl=total/n if n else None)


def compare(results, reference):
    data = metrics(results)
    matched = [reference[r["uid"]] for r in results]
    pairs = Counter((x["baseline_success"], y["success"]) for x, y in zip(matched, results))
    net = pairs[0,1] - pairs[1,0]
    n = len(results)
    data.update(recovered=pairs[0,1], regressed=pairs[1,0], net=net,
                sr_change_pp=100*net/n if n else None,
                baseline_sr=sum(x["baseline_success"] for x in matched)/n if n else None,
                baseline_spl=math.fsum(x["baseline_spl"] for x in matched)/n if n else None)
    return data


def terminal(run, record, row, sector):
    uid = row["episode_uid"]
    m = read(run/"outcome.json")
    actual = m["metrics"]["metrics"]
    require(m["identity"] == record["uid"] == uid and
            record["global_index"] == int(row["global_index"]) and
            record["category"] == row["target_category"] and
            record["source_tag"] == row["failure_reason"] and
            record["hook"] == b.LATEST and read(run/"exit.json")["returncode"] == 0 and
            read(run/"birth.json")["sources"][FILE] == sector and
            read(run/"single_env.json")["spec_sha256"] == row["spec_sha256"] and
            actual["success"] == record["success"] and actual["spl"] == record["spl"] and
            record["reason"] == m["metrics"]["failure_reason"], "invalid terminal "+uid)


def inventory():
    for p, expected in FILES.items():
        require(sha(p) == expected, "input changed: "+str(p))
    with MASTER.open(encoding="utf-8-sig", newline="") as src:
        full = list(csv.DictReader(src))
    check_server(full, b.SPECS)
    by_uid = {r["episode_uid"]: r for r in full}
    registry = read(REG)
    require(len(full) == len(by_uid) == len(registry["queue"]) == 2000, "input count")
    roster = []
    for reg in registry["queue"]:
        raw = by_uid[reg["historical_uid"]]
        row = {k:raw[k] for k in KEYS}
        idx = int(row["global_index"])
        hist = json.loads(raw["metrics_json"])
        row.update(spec=f"{idx:04d}.json", policy_diff=int(raw["policy_diff"]),
                   baseline_success=int(raw["success"]), baseline_spl=float(hist["spl"]))
        spec = read(b.check_spec(row))
        digest = hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",",":"), allow_nan=False).encode()).hexdigest()
        require(digest == reg["spec_sha"] and idx == reg["index"] and reg["scene"] == spec["scene"]
                and reg["historical_policy"] == row["policy_sha256"] and
                row["baseline_success"] == hist["success"] and
                0 <= row["baseline_spl"] <= row["baseline_success"], "registry mismatch")
        roster.append(row)
    require({int(x["global_index"]) for x in roster} == set(range(2000)), "index gap")
    require(sum(r["baseline_success"] for r in roster) == 1290, "unexpected historical series")
    # The transition between thresholds had one separate receipt. The GPU transfer
    # is different: its retained trial is already present in C/results.jsonl.
    strict = lines(A/"results.jsonl") + [read(B/"boundary_verified.json")]
    relaxed = lines(B/"results.jsonl") + lines(C/"results.jsonl")
    last = read(C/"final.json")
    require(last["complete"] and not last["pending"] and not last["unresolved"], "unfinished carry-over")
    require(len(strict) == 14 and len(relaxed) == 78, "threshold cohorts")
    prior = strict + relaxed
    todo = select(roster, prior)
    require(len(todo) == 1908 and {r["uid"] for r in prior} ==
            {r["episode_uid"] for r in b.inventory(A)}, "wrong carry-over set")
    lookup = {r["episode_uid"]:r for r in roster}
    for i, record in enumerate(prior):
        row = lookup[record["uid"]]
        sector = OLD_SHA if i < 14 else NEW_SHA
        terminal(Path(record["path"]), record, row, sector)
        threshold = 0.0 if i < 14 else .005
        require(record.get("side_unknown_fraction", 0.0) == threshold, "depth cohort")
        record.update(side_unknown_fraction=threshold, sector_sha256=sector)
    require(metrics(prior)["success"] == 41, "carry-over changed")
    return todo, prior, lookup


def machine():
    mem = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
               if line.startswith("MemAvailable:"))
    return dict(free_ram_gib=mem/2**20, free_disk_gib=shutil.disk_usage(RUNS).free/2**30,
                load=os.getloadavg()[0])


def ready(free, warm, state):
    return (free >= LIMITS["warm_mib" if warm else "cold_mib"] and
            state["free_ram_gib"] >= LIMITS["ram_gib"] and
            state["free_disk_gib"] >= LIMITS["disk_gib"] and state["load"] < LIMITS["load_1m"])


class Lane(b.Slot):
    def vision_base(self):
        start = 18000 + 3000*self.gpu
        return b.pair_port(range(start,start+3000,3))

    def attempt(self, row, dst):
        result = super().attempt(row,dst)
        terminal(dst/"run", result, row, NEW_SHA)
        return result


class Remaining(b.Batch):
    slot_type = Lane

    def __init__(self, root, todo, gpus, prior, lookup):
        super().__init__(root, todo, gpus)
        self.prior, self.lookup = prior, lookup
        self.previous = metrics(prior)
        self.cached = None
        self.event("batch","prepared")

    def resources(self, slot, free):
        # Never start an episode near the expiry of its private endpoints.
        if slot.procs and (time.time()-slot.start >= b.LEASE-5*3600 or
                           not all(p.poll() is None for p in slot.procs.values())):
            slot.stop()
            free = b.services.free(slot.gpu)
        if ready(free, bool(slot.procs), machine()) and b.services.ready(14181, "gdino"):
            return True
        if slot.procs:
            slot.stop()
        return False

    def after_ready(self, slot):
        free = b.services.free(slot.gpu)
        if ready(free, True, machine()):
            return True
        with self.lock:
            self.event(slot.gpu,"waiting_after_service_start",free_mib=free)
        return False

    def extra_status(self, rows, stage):
        if self.cached is None or stage == "verified":
            all_rows = self.prior + rows
            overall = compare(all_rows, self.lookup)
            self.cached = dict(overall=overall, overall_success=overall["success"],
                               overall_sr=overall["sr"], overall_spl=overall["spl"],
                               new_only=compare(rows, self.lookup),
                               by_threshold={str(v):compare([r for r in all_rows if r["side_unknown_fraction"]==v],
                                                            self.lookup) for v in (0.0,0.005)})
            if rows:
                with (self.root/"cumulative.jsonl").open("a") as dst:
                    dst.write(json.dumps(dict(uid=rows[-1]["uid"], t=time.time(), **overall))+"\n")
        return self.cached


def preflight(gpus):
    require(sys.executable == b.PY and Path.cwd() == HERE, "wrong working directory or interpreter")
    require(gpus and len(set(gpus)) == len(gpus) and set(gpus) <= set(range(4)), "GPU selection")
    q = read(C/"queue.json")
    b.POLICY, b.COMMIT, b.HOOK, b.collect = Path(q["policy_path"]), POLICY_COMMIT, b.LATEST, checked
    require(q["commit"] == head(b.POLICY) == POLICY_COMMIT and q["hook"] == b.LATEST
            and q["side_unknown_fraction"] == .005 and q["env"] == b.ENV and
            sha(b.POLICY/"scripts"/FILE) == NEW_SHA == q["sector_sha256"] and
            sha(b.POLICY/"scripts/ch4_reconcile.py") == b.LATEST_SHA, "policy configuration")
    for folder in (HERE,b.POLICY):
        require(not subprocess.check_output(["git","-C",str(folder),"status","--porcelain"]), "dirty checkout")
    todo, prior, lookup = inventory()
    import services
    b.services = services
    hw = subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,name,driver_version,memory.total",
                                  "--format=csv"],text=True)
    info = dict(state=machine(),gpu_info=hw,free_mib={g:services.free(g) for g in gpus},
                gdino=services.ready(14181,"gdino"), qwen=read(b.QREF)["model"])
    print(json.dumps(dict(remaining=len(todo),previous=metrics(prior),next_uids=[r["episode_uid"]
          for r in todo[:4]],reserved=LIMITS,**info)),flush=True)
    return todo, prior, lookup, info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--gpus",nargs="+",type=int,default=[3,1,0,2])
    p.add_argument("--check",action="store_true")
    args = p.parse_args()
    root = args.root.resolve()
    require(root.parent == RUNS and not root.exists(), "new run directory required")
    todo, prior, lookup, info = preflight(args.gpus)
    if args.check:
        return
    root.mkdir()
    write(root/"queue.json",dict(rows=todo,env=b.ENV,commit=b.COMMIT,supervisor=head(HERE),
          gpus=args.gpus,started=time.time(),pid=os.getpid(),argv=sys.argv,requested="remaining_1908",
          hook=b.HOOK,policy_path=str(b.POLICY),hook_sha256=b.LATEST_SHA,sector_sha256=NEW_SHA,
          previous=metrics(prior),side_unknown_fraction=.005,per_band_max_unknown=76,limits=LIMITS,
          sources={str(k):v for k,v in FILES.items()},host=info,registry=read(REG)["queue_sha"]))
    write(root/"carryover.json",prior)
    write(root/"comparison_reference.json",lookup)
    batch = Remaining(root,todo,args.gpus,prior,lookup)
    batch.run()
    write(root/"overall_final.json",dict(**batch.cached,results=batch.prior+list(batch.results.values())))


if __name__ == "__main__":
    main()
