"""Summarize paired, fixed-seed Chapter 4 outcomes against one preregistered JSONL queue.

Required identity fields per result: uid, scene, row_sha256, arm, seed, status.
Complete runs require success (0/1), spl (0..1), and integer action_count.
Optional: path_length_m, review_calls, runtime_s, trigger_count. Missing values
stay missing; zero-trigger runs contribute to navigation and trigger denominators.
"""
import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path


METRICS=("success","spl","action_count","path_length_m","review_calls","runtime_s",
         "trigger_count","triggered")
COUNT_FIELDS={"action_count","review_calls","trigger_count"}


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as f:
        for n,line in enumerate(f,1):
            if line.strip():
                try:
                    yield json.loads(line)
                except (ValueError,TypeError) as exc:
                    raise ValueError(f"{path}, line {n}: {exc}") from exc


def identity(rows):
    unique={}
    hashes=set()
    source_addresses=set()
    role=None
    for r in rows:
        uid=r["uid"]
        if uid in unique:
            raise ValueError("Duplicate preregistered uid: "+uid)
        if not r.get("scene") or not r.get("row_sha256") or not r.get("cohort"):
            raise ValueError("Incomplete cohort identity")
        if r["row_sha256"] in hashes:
            raise ValueError("Duplicate source row hash in registered queue")
        hashes.add(r["row_sha256"])
        if "row_index" in r:
            address=(r["scene"],r["row_index"])
            if address in source_addresses:
                raise ValueError("Duplicate source address in registered queue")
            source_addresses.add(address)
        if role is not None and role!=r["cohort"]:
            raise ValueError("Summary input mixes cohort roles")
        role=r["cohort"]
        unique[uid]=r
    if not unique:
        raise ValueError("Empty cohort")
    return unique


def validate_outcome(r):
    for name in ("success","spl","action_count"):
        if r.get(name) is None:
            raise ValueError(f"Missing {name} in completed {r['uid']}")
    for name in METRICS[:-1]:
        v=r.get(name)
        if v is None:
            continue
        if not isinstance(v,(int,float)) or not math.isfinite(v) or v < 0:
            raise ValueError(f"Invalid {name} for {r['uid']}")
        if name in COUNT_FIELDS and (int(v)!=v or isinstance(v,bool)):
            raise ValueError(f"Invalid event count for {r['uid']}: {name}")
    if r["success"] not in (0,1) or not 0<=r["spl"]<=1 or r["spl"]>r["success"]+1e-8:
        raise ValueError("Invalid SR/SPL for "+r["uid"])


def interval(values):
    if not values:
        return None
    values=sorted(values)
    def quantile(q):
        x=(len(values)-1)*q
        lo=int(x)
        return values[lo]+(x-lo)*(values[math.ceil(x)]-values[lo])
    return [quantile(.025),quantile(.975)]


def summarize(queue, result_rows, baseline, candidate, seed, bootstraps=2000, bootstrap_seed=411):
    if baseline==candidate or bootstraps<1:
        raise ValueError("Require distinct arms and a positive bootstrap count")
    cohort=identity(queue)
    arms=(baseline,candidate)
    records={arm:{} for arm in arms}
    for r in result_rows:
        arm=r["arm"]
        uid=r["uid"]
        if arm not in records or str(r["seed"])!=str(seed):
            raise ValueError(f"Unexpected arm or seed in {uid}; use single-seed inputs")
        expected=cohort.get(uid)
        if not expected or any(expected[f]!=r.get(f) for f in ("scene","row_sha256")):
            raise ValueError(f"Unregistered or mismatched episode: {uid}")
        if "cohort" in r and expected["cohort"]!=r["cohort"]:
            raise ValueError("Wrong cohort role for "+uid)
        if uid in records[arm]:
            raise ValueError(f"Duplicate result for {uid}, {arm}, {seed}")
        if not isinstance(r.get("status"),str) or not r["status"].strip():
            raise ValueError("Missing run status for "+uid)
        if r["status"]=="complete":
            validate_outcome(r)
        records[arm][uid]=r
    statuses={arm:Counter() for arm in arms}
    missing={arm:[] for arm in arms}
    bad=defaultdict(list)
    values=defaultdict(lambda:defaultdict(list))
    transitions=Counter({"00":0,"01":0,"10":0,"11":0})
    per_episode=[]
    for uid,c in cohort.items():
        pair=[records[arm].get(uid) for arm in arms]
        for arm,row in zip(arms,pair):
            if row is None:
                missing[arm].append(uid)
                statuses[arm]["missing"]+=1
            else:
                statuses[arm][row["status"]]+=1
                if row["status"]!="complete":
                    bad[arm].append([uid,row["status"]])
        if not all(r is not None and r["status"]=="complete" for r in pair):
            continue
        transition="".join(str(int(r["success"])) for r in pair)
        transitions[transition]+=1
        delta={}
        for k in METRICS:
            if k=="triggered":
                pairvals=[None if r.get("trigger_count") is None else int(r["trigger_count"]>0) for r in pair]
            else:
                pairvals=[r.get(k) for r in pair]
            if any(v is None for v in pairvals):
                continue
            a,b=pairvals
            values[k][c["scene"]].append((a,b))
            delta[k]=b-a
        per_episode.append(dict(uid=uid,scene=c["scene"],transition=transition,delta=delta))
    enough=len(per_episode)==len(cohort)
    scenes=sorted({r["scene"] for r in cohort.values()})
    rng=random.Random(bootstrap_seed)
    weights=[Counter(rng.choices(scenes,k=len(scenes))) for _ in range(bootstraps)]
    metrics={}
    for k in METRICS:
        grouped=values[k]
        total=sum(map(len,grouped.values()))
        if not total:
            metrics[k]=dict(n=0,mean_baseline=None,mean_candidate=None,delta=None,
                            delta_scene_bootstrap_95=None)
            continue
        scene_sums={s:(len(v),sum(x[0] for x in v),sum(x[1] for x in v)) for s,v in grouped.items()}
        a=sum(x[1] for x in scene_sums.values())/total
        b=sum(x[2] for x in scene_sums.values())/total
        ci=[]
        if len(scene_sums)>1:
            for w in weights:
                n=sum(w[s]*row[0] for s,row in scene_sums.items())
                if n:
                    ci.append(sum(w[s]*(row[2]-row[1]) for s,row in scene_sums.items())/n)
        metrics[k]=dict(n=total, contributing_scenes=len(scene_sums),
                        mean_baseline=a,mean_candidate=b,delta=b-a,
                        delta_scene_bootstrap_95=interval(ci),
                        per_scene={s:dict(n=n,delta=(v-u)/n) for s,(n,u,v) in scene_sums.items()})
    complete_count=len(per_episode)
    recovered,lost=transitions["01"],transitions["10"]
    base_failed=transitions["00"]+recovered
    base_ok=transitions["11"]+lost
    return dict(primary_eligible=enough,cohort=next(iter(cohort.values()))["cohort"],
                n_registered=len(cohort), n_complete_pairs=complete_count,seed=str(seed),arms=list(arms),
                status_by_arm=statuses,missing_by_arm=missing,noncomplete_by_arm=dict(bad),
                estimated_population="full_registered_cohort" if enough else "paired_completers_only",
                success_transitions=transitions,recovered=recovered,regressed=lost,
                recovery_rate=recovered/base_failed if base_failed else None,
                regression_rate=lost/base_ok if base_ok else None,
                net_sr_percentage_points=100*(recovered-lost)/complete_count if enough else None,
                bootstrap=dict(unit="physical_scene",draws=bootstraps,seed=bootstrap_seed),
                metrics=metrics,per_episode=per_episode)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort",type=Path,required=True)
    p.add_argument("--results",type=Path,nargs="+",required=True)
    p.add_argument("--baseline",required=True)
    p.add_argument("--candidate",required=True)
    p.add_argument("--seed",required=True)
    p.add_argument("--draws",type=int,default=2000)
    p.add_argument("--bootstrap-seed",type=int,default=411)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seal",type=Path,help="Defaults to a sibling register.json or seal.json")
    args=p.parse_args()
    result=summarize(read_jsonl(args.cohort),(r for f in args.results for r in read_jsonl(f)),
                     args.baseline,args.candidate,args.seed,args.draws,args.bootstrap_seed)
    inputs=[args.cohort,*args.results]
    result["input_sha256"]={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs}
    seals=[args.seal] if args.seal else [args.cohort.parent/"register.json",args.cohort.parent/"seal.json"]
    seal=next((p for p in seals if p.is_file()),None)
    if seal is not None:
        document=json.loads(seal.read_text(encoding="utf-8"))
        if "queues" in document:
            entry=document["queues"].get(result["cohort"],{})
            expected=entry.get("file_sha256")
        else:
            expected=document.get("file_sha256",{}).get(args.cohort.name)
        if not expected or expected!=result["input_sha256"][str(args.cohort)]:
            raise ValueError("Queue contents do not match the frozen registration")
        result["seal_sha256"]=hashlib.sha256(seal.read_bytes()).hexdigest()
    else:
        if args.seal:
            raise FileNotFoundError(args.seal)
        result["seal_sha256"]=None
    result["queue_registration_verified"]=seal is not None
    result["primary_eligible"]=result["primary_eligible"] and seal is not None
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(result,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    return 0 if result["primary_eligible"] else 2


if __name__=="__main__":
    raise SystemExit(main())
