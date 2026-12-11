"""Execute a sealed cohort block with a fixed source revision and append-only attempts."""
import argparse
import collections
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

from source_pair import digest,read_gzip,run_arm,save


def read_rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def locked_plan(path,plan):
    if not path.exists():
        save(path,plan)
    elif json.loads(path.read_text())!=plan:
        raise ValueError("Existing wave uses a different snapshot, cohort or intervention")


def check_row(row):
    shard=Path(row["source"])
    if digest(shard)!=row["source_sha256"]:
        raise ValueError("Registered shard differs")
    ep=read_gzip(shard)["episodes"][row["row_index"]]
    if hashlib.sha256(json.dumps(ep,sort_keys=True).encode()).hexdigest()!=row["row_sha256"]:
        raise ValueError("Registered raw row differs")
    return shard.parent.parent.name


def summarize(row,dest,arm,elapsed):
    outcome=json.loads((dest/"outcome.json").read_text())
    source=outcome["metrics"]["metrics"]
    prefix=read_rows(dest/"prefix.jsonl")
    if [r["action"] for r in prefix]!=outcome["actions"]:
        raise ValueError("Actual Habitat-returned actions disagree with policy steps")
    events=collections.Counter()
    first=None
    for path in dest.glob("ch4_*.jsonl"):
        for r in read_rows(path):
            events[r["event"]]+=1
            if r["event"]=="frontier" and r.get("proposed") is not None and r["proposed"]!=r["native"]:
                events["frontier_turn_would_differ"]+=1
                if r["executed"]!=r["native"]:
                    events["frontier_turn_changed"]+=1
                    if first is None:first=r["t"]
            if path.name=="ch4_linked.jsonl":
                if r["event"]=="next_evidence" and r["informative"]:events["linked_new_view"]+=1
                if r["event"]=="action" and r["native"]!=r["executed"]:
                    events["linked_action_changed"]+=1
                    if first is None:first=r["t"]
            if r["event"] in ("shared_handoff","primitive") and first is None:
                first=r["t"]
    if not prefix:
        raise ValueError("Missing policy prefix")
    dimensions={len(r["gps"]) if r.get("gps") is not None else 0 for r in prefix}
    gps_dim=next(iter(dimensions)) if len(dimensions)==1 else 0
    gps_length=None
    if gps_dim in (2,3):
        gps_length=sum(math.dist(i["gps"],j["gps"]) for i,j in zip(prefix,prefix[1:]))
    path_prefix=gps_length if gps_dim==3 else None
    complete_length=source.get("traveled_distance",source.get("path_length"))
    if complete_length is None and prefix[-1]["action"]!=1:
        complete_length=path_prefix
    return dict(uid=row["uid"],scene=row["scene"],category=row["category"],row_sha256=row["row_sha256"],
        seed=100,arm=arm,status="complete",success=int(source["success"]),spl=source["spl"],
        action_count=len(prefix),review_calls=len(read_rows(dest/"draws.jsonl")),runtime_s=elapsed,
        trigger_count=events["option"],shared_handoff_steps=events["shared_handoff"],common_opportunities=events["common_opportunity"],
        frontier_turn_proposed=events["frontier_turn_would_differ"],frontier_turn_changed=events["frontier_turn_changed"],
        linked_sources=events["source"],linked_new_views=events["linked_new_view"],linked_action_changes=events["linked_action_changed"],
        first_changed_decision_opportunity=first,record=str(dest),
        path_length_m=complete_length,pre_action_gps_path_length_m=gps_length,gps_dim=gps_dim,
        unobserved_terminal_forward=prefix[-1]["action"]==1,
        action_latency_p50_s=sorted(r["elapsed_s"] for r in prefix)[len(prefix)//2])


def one(row,base,arm,split,gpu):
    folder=base/(f'{row["scene"]}_{row["row_index"]}_{arm}')
    folder.mkdir(exist_ok=True)
    valid=[]
    for p in sorted(folder.glob("attempt_*/record.json")):
        record=json.loads(p.read_text())
        if record["status"]=="complete":
            valid.append(record)
    if len(valid)>1: raise ValueError("Duplicate completed runs in one arm")
    if valid:return valid[0]
    numbers=[int(p.name.split("_")[-1]) for p in folder.glob("attempt_*")]
    dest=folder/f"attempt_{max(numbers,default=0)+1:03d}"
    start=time.monotonic()
    try:
        run_arm(dest,row["scene"],row["row_index"],split,arm,500,gpu)
        result=summarize(row,dest,arm,time.monotonic()-start)
    except BaseException as error:
        if dest.is_dir():
            save(dest/"failed_run.json",dict(uid=row["uid"],arm=arm,elapsed=time.monotonic()-start,
                                            reason=repr(error)))
        raise
    save(dest/"record.json",result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohorts",type=Path)
    p.add_argument("cohort",choices=("fit","development","heldout","historical_discovery"))
    p.add_argument("out",type=Path)
    p.add_argument("--qwen",type=Path,required=True)
    p.add_argument("--vision",type=Path,required=True)
    p.add_argument("--offset",type=int,required=True)
    p.add_argument("--count",type=int,required=True)
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--arms",nargs="+",choices=("baseline","sham","shared","evidence","direct","fixed","active","history_active",
                    "one_frontier","one_direct","one_review","frontier_shadow","frontier_align",
                    "linked_shadow","linked_memory","linked_forward","linked_active"),required=True)
    a=p.parse_args()
    if len(set(a.arms))!=len(a.arms) or a.count<1 or a.offset<0:
        raise ValueError("Invalid arm or cohort selection")
    registry=json.loads((a.cohorts/"register.json").read_text())
    path=a.cohorts/(a.cohort+".jsonl")
    if digest(path)!=registry["queues"][a.cohort]["file_sha256"]:raise ValueError("Cohort SHA differs")
    rows=read_rows(path)[a.offset:a.offset+a.count]
    if len(rows)!=a.count or len({r["uid"] for r in rows})!=len(rows):
        raise ValueError("Invalid registered slice")
    a.out.mkdir(parents=True,exist_ok=True)
    lock=(a.out/"run.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    gpu_lock=(a.qwen.parent/f".ch4_policy_gpu{a.gpu}.lock").open("a")
    fcntl.flock(gpu_lock,fcntl.LOCK_EX)
    code=subprocess.check_output(["git","-C",str(Path(__file__).parent),"rev-parse","HEAD"],text=True).strip()
    qwen=json.loads((a.qwen/"plan.json").read_text())["ports"]["qwen"]
    vision=json.loads((a.vision/"plan.json").read_text())["ports"]
    service_identity=dict(qwen_snapshot=Path(qwen["model"]).resolve().name,qwen_launch_sha=qwen["launch_source"],
            vision={name:[details["module_sha"],details["weight_sha"]] for name,details in sorted(vision.items())})
    locked_plan(a.out/"wave.json",dict(code=code,cohort=a.cohort,cohort_sha=digest(path),service_identity=service_identity,
            offset=a.offset,count=a.count,arms=a.arms,paired_request_seeds=True,default_native_step_limit=500,
            render_gpu=os.environ.get("CH4_RENDER_PHYSICAL_GPU"),policy_gpu=a.gpu,
            slabbed_lookup=os.environ.get("CH4_NATIVE_VOXEL_MEMORY")!="1"))
    env=json.loads((a.qwen/"ready.json").read_text())["env"]
    os.environ.update(env,OPENAI_API_KEY="local",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",CH4_PAIRED_TRACE="1")
    for row in rows:
        split=check_row(row)
        for arm in a.arms:
            if any((lease/"released.json").exists() for lease in (a.qwen,a.vision)):
                raise RuntimeError("Service lease ended; resume this snapshot with the same model")
            if shutil.disk_usage(a.out).free<8*1024**3:
                raise RuntimeError("Output space too low")
            print("RUN",row["uid"],arm,flush=True)
            result=one(row,a.out,arm,split,a.gpu)
            print("RESULT",json.dumps(result),flush=True)
    if not (a.out/"completed.json").exists():
        save(a.out/"completed.json",dict(episodes=len(rows),arms=a.arms))


if __name__=="__main__":
    main()
