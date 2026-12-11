"""Pair observational early release with the already completed natural fixed-camera branches."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from cohort_wave import check_row,read_rows,summarize,locked_plan
from linked_transfer_wave import lease
from source_pair import digest,run_arm,save


def run(a):
    a.out.mkdir(parents=True,exist_ok=True)
    guard=(a.out/"worker.lock").open("a")
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    spec=json.loads((a.fixed/"plan.json").read_text())
    proto=json.loads((a.source/"protocol.json").read_text())
    row,=[q for q in proto["samples"] if q["uid"]==spec["uid"]]
    split=check_row(row)
    schedule={arm:seq for arm,seq in spec["schedule"].items() if len(seq)>1}
    criteria=["new_positive_review","native_goal_available"]
    locked_plan(a.out/"plan.json",dict(source=digest(a.source/"protocol.json"),fixed=digest(a.fixed/"plan.json"),
        schedule=schedule,criteria=criteria,cap=500,posthoc=True,
        intervention="Start the identical originally scheduled diagnostic camera motion. In one arm relinquish immediately on an actual native positive contour review; in the other on availability of a native target goal, retaining initialization, mapping and STOP. Neither oracle categories nor the archived decision time drive the semantic exit.",
        code=subprocess.check_output(["git","-C",str(Path(__file__).parent),"rev-parse","HEAD"],text=True).strip()))
    for criterion in criteria:
        for arm,cmds in schedule.items():
            out=a.out/(arm+"_"+criterion)
            out.mkdir(exist_ok=True)
            if (out/"comparison.json").exists():continue
            base,=list((a.fixed/arm).glob("attempt_*/record.json"))
            previous=json.loads(base.read_text())
            locked_plan(out/"prelude.json",dict(source_rgb=spec["source_rgb"],commands=cmds,release=criterion))
            while True:
                lock=(a.root/".ch4_policy_gpu3.lock").open("a")
                fcntl.flock(lock,fcntl.LOCK_EX)
                try:
                    q=lease(a.root,a.out,Path(__file__).with_name("services.py"),"qwen",a.root/"qwen04")
                    v=lease(a.root,a.out,Path(__file__).with_name("services.py"),"vision",a.root/"vision03")
                    if not (q and v):continue_after=True
                    else:
                        continue_after=False
                        env=json.loads((q/"ready.json").read_text())["env"]
                        os.environ.update(env,OPENAI_API_KEY="local",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                            CH4_INITIAL_FORK=str(out/"prelude.json"),CH4_PAIRED_TRACE="1",CH4_RENDER_PHYSICAL_GPU="2")
                        attempt=out/f"attempt_{time.time_ns()}"
                        start=time.monotonic()
                        try:run_arm(attempt,row["scene"],row["row_index"],split,"sham",500,3)
                        except subprocess.CalledProcessError:
                            if not any((p/"released.json").exists() for p in (q,v)):raise
                            continue_after=True
                        else:
                            rec=summarize(row,attempt,criterion,time.monotonic()-start)
                            prefix=read_rows(attempt/"prefix.jsonl")
                            orig=read_rows(base.parent/"prefix.jsonl")
                            fork=read_rows(attempt/"initial_fork.jsonl")
                            release=next((e for e in fork if e["event"]=="release"),None)
                            horizon=release["t"] if release else min(len(orig),len(prefix))
                            same=all(orig[i]["action"]==prefix[i]["action"] and orig[i]["pre"]==prefix[i]["pre"]
                                     for i in range(min(horizon,len(prefix),len(orig))))
                            common=horizon<=min(len(orig),len(prefix)) and same
                            if release and horizon<min(len(orig),len(prefix)):common=common and orig[horizon]["pre"]==prefix[horizon]["pre"]
                            def matched_calls(p):
                                keys=("t","request","occurrence","seed","answer_sha256")
                                return [tuple(q[k] for k in keys) for q in read_rows(p/"draws.jsonl")
                                        if q["t"]<=horizon]
                            common_calls=matched_calls(attempt)==matched_calls(base.parent)
                            rec.update(triggered=any(e["event"]=="trigger" for e in fork),release=release,
                                delivered=[e["action"] for e in fork if e["event"]=="prelude_action"],
                                prefix_bound=common,predecision_reviews_equal=common_calls,
                                whole_trace_equal=common and common_calls and not release and len(orig)==len(prefix))
                            save(attempt/"record.json",rec)
                            save(out/"comparison.json",dict(original=previous,actual=rec,original_record_sha=digest(base),
                                paired_success=int(rec["success"])-int(previous["success"]),paired_spl=rec["spl"]-previous["spl"],
                                delta_actions=rec["action_count"]-previous["action_count"]))
                finally:lock.close()
                if not continue_after:break
                time.sleep(15)
            time.sleep(1)
    save(a.out/"complete.json",dict(branches=len(schedule)*len(criteria)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","source","fixed","out"):p.add_argument(n,type=Path)
    run(p.parse_args())
