"""Measure immediately alternating yaw runs in registered historical action streams."""
import argparse
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import re
import numpy as np

if __package__:
    from .source_pair import digest,save
else:
    from source_pair import digest,save


STEP=re.compile(r"Step: (\d+) \| Mode: ([^|]+?) \| Action: (\d+)")


def runs(actions):
    intervals=[]
    first,last=None,None
    for t,(mode,action) in enumerate(actions):
        is_turn=mode=="explore" and action in (2,3)
        if first is not None and (not is_turn or last==action):
            if t-first>=4:intervals.append([first,t-1])
            first=None
        if is_turn and first is None:first=t
        last=action
    if first is not None and len(actions)-first>=4:
        intervals.append([first,len(actions)-1])
    return intervals


def extract(record,steps):
    if [x[0] for x in steps]!=list(range(len(steps))) or len(steps)!=int(record["action_print_count"]):
        raise ValueError(f"Discontinuous episode {record['episode_uid']}")
    acts=[(mode,action) for _,mode,action in steps]
    full=runs(acts)
    early=runs(acts[:64])
    explore=[int(mode=="explore") for mode,_ in acts]
    dist=float(record["initial_geodesic_distance"])
    return dict(uid=record["episode_uid"],scene=record["scene_id"],category=record["target_category"],
                version=record["policy_sha256"] or record["policy_sha256_inferred"] or "unknown",
                distance_bin=int(dist>=5)+int(dist>=10) if np.isfinite(dist) else -1,
                success=int(float(record["success"])),returned_actions=len(acts),explore_actions=sum(explore),
                early_exposure_windows=sum(sum(explore[t:t+4])==4 for t in range(max(0,min(len(acts),64)-3))),
                full_exposure_windows=sum(sum(explore[t:t+4])==4 for t in range(max(0,len(acts)-3))),
                intervals=full,early_intervals=early)


def read_index(index):
    with index.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    if len({r["episode_uid"] for r in rows})!=len(rows):
        raise ValueError("Duplicate episode identity")
    grouped=defaultdict(list)
    for r in rows:grouped[r["stdout_path"]].append(r)
    data=[]
    for fname,ordered in grouped.items():
        ordered.sort(key=lambda r:int(r["stdout_start_line"]))
        with Path(fname).open(errors="replace") as f:
            lineno=0
            for r in ordered:
                start,end=int(r["stdout_start_line"]),int(r["stdout_end_line"])
                if lineno>=start:raise ValueError("Overlapping original run intervals")
                steps=[]
                for line in f:
                    lineno+=1
                    if lineno>=start:
                        match=STEP.search(line)
                        if match:steps.append((int(match[1]),match[2].strip().lower(),int(match[3])))
                    if lineno==end:break
                data.append(extract(r,steps))
    return data


def comparable(rows):
    cells=defaultdict(lambda:[[],[]])
    for r in rows:
        key=(r["scene"],r["category"],r["version"],r["distance_bin"])
        cells[key][r["success"]].append(bool(r["early_intervals"]))
    weighted=defaultdict(lambda:np.zeros(2))
    n=Counter()
    for (scene,*_), (failure,success) in cells.items():
        if not failure or not success:continue
        weight=len(failure)*len(success)/(len(failure)+len(success))
        weighted[scene]+=np.array([(np.mean(failure)-np.mean(success))*weight,weight])
        n["cells"]+=1
        n["failure"]+=len(failure)
        n["success"]+=len(success)
    if not weighted:return None
    arr=np.stack(list(weighted.values()))
    rng=np.random.default_rng(20261212)
    draw=rng.multinomial(len(arr),[1/len(arr)]*len(arr),size=5000)@arr
    pooled=arr.sum(axis=0)
    return dict(in_overlap=dict(n),physical_scenes=len(arr),early_failure_minus_success=pooled[0]/pooled[1],
                scene_percentile95=np.quantile(draw[:,0]/draw[:,1],[.025,.975]).tolist())


def metrics(rows):
    groups={}
    for success in (0,1):
        rs=[r for r in rows if r["success"]==success]
        summary={"episodes":len(rs),"early_stops_before_64_actions":sum(r["returned_actions"]<64 for r in rs)}
        for sub,key,expo in (("early","early_intervals","early_exposure_windows"),("complete","intervals","full_exposure_windows")):
            lengths=[[j-i+1 for i,j in r[key]] for r in rs]
            windows=sum(r[expo] for r in rs)
            positive=sum(max(0,v-3) for ep in lengths for v in ep)
            summary[sub]=dict(episodes_with_at_least_one={k:sum(any(v>=k for v in ep) for ep in lengths) for k in (4,6,8)},
                 eligible_4step_windows=windows,alternating_4step_windows=positive,
                 per_1000_eligible_windows=1000*positive/windows if windows else None)
        groups[str(success)]=summary
    return dict(groups=groups,early_exact_strata=comparable(rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("index",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    rows=read_index(a.index)
    a.out.mkdir(parents=True,exist_ok=False)
    with (a.out/"episodes.jsonl").open("x") as f:
        for r in rows:f.write(json.dumps(r)+"\n")
    result=metrics(rows)
    save(a.out/"summary.json",dict(index_sha256=digest(a.index),summary=result,
          protocol="Maximal adjacent alternating LEFT/RIGHT in native explore mode, >=4 actions. Both intended rotations. No image identity or causal label inferred. First 64 returned actions counts early STOP in denominator."))
    print(json.dumps(result))
