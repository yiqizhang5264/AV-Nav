"""Produce complete matched navigation metrics for two certified canonical cohorts, withholding interim efficacy."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path

import numpy as np

from resume_episode import canonical_hash,file_hash


COHORT_SHA="3834ee81c7e0597bf0ce7d52e8839569a13a190234396619df10305a50dc0be5"
PAIR_FIELDS=("scene","row_index","raw_episode_id","category","split","row_sha256","shard_sha256","canonical_episode_sha256",
             "step_budget","seed","service_revision_sha256","render_gpu","voxel_memory_mode","paired_trace",
             "runner_commit","policy_sha256","runtime_sha256","source_manifest_sha256","adapter_sha256","output_mode","policy_gpu","initial_fork")


def read(p):return json.loads(p.read_bytes())


def cohort(root):
    p=read(root/"registry.json")
    if p["cohort_sha"]!=COHORT_SHA or p["count"]!=2000 or len(p["queue"])!=2000 or canonical_hash(p["queue"])!=p["queue_sha"]:
        raise ValueError("Only the 2,000 sealed historical HM3Dv1 identities are eligible here")
    index={x["uid"]:x["index"] for x in p["queue"]}
    if len(index)!=2000 or set(index.values())!=set(range(2000)):raise ValueError("Duplicate or incomplete input registry")
    done={u for u,i in index.items() if (root/"slots"/f"{i:04d}"/"canonical_completed.json").is_file()}
    return index,done


def record(root,i):
    slot=root/"slots"/f"{i:04d}";spec=read(root/"specs"/f"{i:04d}.json")
    seal=read(slot/"canonical_completed.json");raw=read(slot/"completed.json");folder=slot/raw["attempt"]
    if seal["spec_sha"]!=canonical_hash(spec) or raw["spec_sha256"]!=seal["spec_sha"] or seal["attempt"]!=raw["attempt"]:
        raise ValueError("Nonmatching verified receipt")
    for group in (raw["files"],seal["additional_files"]):
        for path,digest in group.items():
            if file_hash(folder/path)!=digest:raise ValueError("Evidence changed in "+str(folder/path))
    metrics=seal["native_metrics"];outcome=read(folder/"outcome.json")
    if metrics!=outcome["metrics"]["metrics"] or outcome["steps"]!=seal["steps"] or outcome["action_sha256"]!=seal["action_sha"]:
        raise ValueError("Native result mismatch")
    path=[]
    with (folder/"prefix.jsonl").open() as f:
        for l in f:
            row=json.loads(l)
            if row["gps"] is None:raise ValueError("Native GPS unavailable")
            path.append(row["gps"])
    distance=float(np.linalg.norm(np.diff(np.asarray(path),axis=0),axis=1).sum()) if len(path)>1 else 0.
    return spec,dict(success=metrics["success"],spl=metrics["spl"],steps=outcome["steps"],
                     observed_path_m=distance,qwen_requests=seal["draws"],worker_s=outcome["elapsed_s"],
                     original_stop_action=int(outcome["actions"][-1]==0),internal_stop_flag=metrics["stop_called"])


def paired_aggregate(pairs,iterations=3000,seed=20261212):
    categories=defaultdict(list);scene_rows=defaultdict(list);costs=("success","spl","steps","observed_path_m","qwen_requests","worker_s")
    cells=Counter()
    for uid,scene,target,a,b in pairs:
        cells[(int(a["success"]),int(b["success"]))]+=1
        v=np.array([b[k]-a[k] for k in costs]);scene_rows[scene].append(v);categories[target].append(v)
    if not pairs:raise ValueError("No paired terminal observations")
    scenes=sorted(scene_rows)
    ns=np.array([len(scene_rows[s]) for s in scenes]);sums=np.array([np.sum(scene_rows[s],axis=0) for s in scenes])
    rng=np.random.default_rng(seed);weights=rng.multinomial(len(scenes),[1/len(scenes)]*len(scenes),size=iterations)
    sampled=(weights@sums)/(weights@ns)[:,None]
    avg=sums.sum(axis=0)/ns.sum();lo,hi=np.quantile(sampled,[.025,.975],axis=0)
    return dict(n=len(pairs),scenes=len(scenes),failure_to_success=cells[0,1],success_to_failure=cells[1,0],
        remained_failure=cells[0,0],remained_success=cells[1,1],net_recovered=cells[0,1]-cells[1,0],
        sr_net_percentage_points=100*float(avg[0]),sr_net_pp_scene_ci95=[100*float(lo[0]),100*float(hi[0])],
        delta={k:dict(mean=float(avg[j]),scene_ci95=[float(lo[j]),float(hi[j])]) for j,k in enumerate(costs)},
        by_category={k:dict(n=len(v),delta=dict(zip(costs,map(float,np.mean(v,axis=0))))) for k,v in categories.items()},
        cost_note="Native GPS path covers observed pre-action locations only. A final unobserved movement is omitted. Worker elapsed time includes model and shared service latency.")


def compare_run(base,candidate):
    left,ld=cohort(base)
    right,rd=cohort(candidate) if candidate is not None and (candidate/"registry.json").is_file() else (left,set())
    if set(left)!=set(right):raise ValueError("Mismatched episode identities")
    if len(ld&rd)!=2000:return dict(state="incomplete",registered=2000,base_completed=len(ld),candidate_completed=len(rd),pairs_completed=len(ld&rd))
    pairs=[]
    for uid in sorted(left):
        sa,a=record(base,left[uid]);sb,b=record(candidate,right[uid])
        if any(sa[k]!=sb[k] for k in PAIR_FIELDS):raise ValueError("Pair input/configuration mismatch for "+uid)
        if sa["arm"]!="baseline" or sb["arm"]!="frozen_candidate":raise ValueError("Verified frozen candidate policy required")
        slot=candidate/"slots"/f"{right[uid]:04d}"
        credentials=read(slot/"candidate_completed.json")
        executed=slot/read(slot/"completed.json")["attempt"]/"candidate_runtime.json"
        if (credentials["artifact"]!=sb["candidate_artifact_sha256"] or file_hash(executed)!=credentials["executed"]
                or read(executed)["artifact_sha256"]!=credentials["artifact"]):
            raise ValueError("Candidate artifact differs from registered execution")
        pairs.append((uid,sa["scene"],sa["category"],a,b))
    return dict(state="complete",summary=paired_aggregate(pairs),cases=[
        dict(uid=uid,scene=s,category=t,baseline=a,candidate=b) for uid,s,t,a,b in pairs])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("baseline",type=Path);p.add_argument("output",type=Path);p.add_argument("--candidate",type=Path);a=p.parse_args()
    report=compare_run(a.baseline,a.candidate)
    with a.output.open("x") as f:json.dump(report,f,indent=2,allow_nan=False)

