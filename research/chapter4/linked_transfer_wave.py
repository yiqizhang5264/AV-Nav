"""Run a bounded native integration check and matched 500-step training ablation."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from cohort_wave import check_row,locked_plan,read_rows,summarize
from continue_fit import lease
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from research.chapter4.linked_policy import MODEL_SHA
from paired_audit import compare,lines
from source_pair import digest,run_arm,save


def evaluate(root,state,cohorts,out,idx,arm,cap):
    folder=out/f"fit_{idx:03d}_{cap}_{arm}"
    folder.mkdir(exist_ok=True)
    records=list(folder.glob("attempt_*/record.json"))
    if len(records)>1:raise ValueError("More than one completed trial")
    if records:return records[0].parent
    here=Path(__file__).parent
    row=read_rows(cohorts/"fit.jsonl")[idx]
    split=check_row(row)
    while True:
        lock=(root/".ch4_policy_gpu3.lock").open("a")
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            q=lease(root,state,here/"services.py","qwen",root/"qwen04")
            v=lease(root,state,here/"services.py","vision",root/"vision03")
            if q and v:
                env=json.loads((q/"ready.json").read_text())["env"]
                os.environ.update(env,CH4_LINKED_MODEL=str(root/"instance_value01/model.json"),
                    CH4_RENDER_PHYSICAL_GPU="2",CH4_PAIRED_TRACE="1",OPENAI_API_KEY="local",
                    HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
                start=time.monotonic()
                path=folder/f"attempt_{time.time_ns()}"
                try:
                    run_arm(path,row["scene"],row["row_index"],split,arm,cap,3)
                except subprocess.CalledProcessError as error:
                    save(path/"failed_transfer.json",dict(reason=str(error),qwen=str(q),vision=str(v)))
                    if not (q/"released.json").exists() and not (v/"released.json").exists():raise
                else:
                    record=summarize(row,path,arm,time.monotonic()-start)
                    record.update(cap=cap,coverage="technical smoke" if cap<500 else "natural episode",
                                  qwen_lease=q.name,vision_lease=v.name,model_sha=MODEL_SHA)
                    save(path/"record.json",record)
                    print("RESULT",row["uid"],cap,arm,record["success"],record["action_count"],
                          record["linked_sources"],record["linked_new_views"],flush=True)
                    return path
        finally:lock.close()
        time.sleep(20)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","cohorts","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    if digest(a.root/"instance_value01/model.json")!=MODEL_SHA:raise ValueError("Wrong model")
    a.out.mkdir(parents=True,exist_ok=True)
    file=(a.out/"manager.lock").open("a")
    fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
    native=list((a.root/"natural_fit01").glob("*_baseline/attempt_*/record.json"))
    if len(native)!=1:raise ValueError("Ambiguous training integration reference")
    natural=native[0].parent
    arms=["baseline","linked_memory","linked_forward","linked_active"]
    locked_plan(a.out/"plan.json",dict(model_sha=MODEL_SHA,queue_sha=digest(a.cohorts/"fit.jsonl"),
        short_reference_prefix_sha=digest(natural/"prefix.jsonl"),smoke=[0,32,["linked_shadow","linked_active"]],
        natural_offsets=[4,8],natural_arms=[arms,list(reversed(arms))],limit=500,
        code=subprocess.check_output(["git","-C",str(Path(__file__).parent),"rev-parse","HEAD"],text=True).strip(),
        scope="One transferable cue per episode. Source and new view from deployed perception, direct motion control, native stopping."))
    sham=evaluate(a.root,a.out,a.cohorts,a.out,0,"linked_shadow",32)
    if not (a.out/"smoke_prefix.json").exists():
        s=lines(sham/"prefix.jsonl")
        native_prefix=lines(natural/"prefix.jsonl")[:len(s)]
        checked=compare(native_prefix,s,lines(natural/"draws.jsonl"),lines(sham/"draws.jsonl"))
        save(a.out/"smoke_prefix.json",checked)
    checked=json.loads((a.out/"smoke_prefix.json").read_text())
    if not checked["all_actions_equal"] or not checked["predecision_inputs_equal"]:
        raise ValueError("Passive probe and native diverged; diagnose before natural transfer")
    evaluate(a.root,a.out,a.cohorts,a.out,0,"linked_active",32)
    for idx,order in ((4,arms),(8,list(reversed(arms)))):
        paths={arm:evaluate(a.root,a.out,a.cohorts,a.out,idx,arm,500) for arm in order}
        for arm in arms[1:]:
            dest=a.out/f"paired_{idx:03d}_{arm}.json"
            if not dest.exists():
                from paired_audit import audit
                save(dest,audit(paths["baseline"],paths[arm]))
    if not (a.out/"completed.json").exists():save(a.out/"completed.json",dict(natural=8,smoke=2))
