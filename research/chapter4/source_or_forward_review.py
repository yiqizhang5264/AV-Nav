"""Compare when to spend a real verifier call and when to move, without a selected-case sample."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from source_pair import digest, save


FOLDS = {"fit288":"f288", "dev60":"g60", "new407":"h407"}
DEPLOYED = Path("/home/zyq/BeliefMapNav-repro/c9800d0-gpu0-vqa-v2-fa7d56b/vlfm")
ALIASES = {"bed":"bed", "chair":"chair", "toilet":"toilet", "plant":"potted plant",
           "tv_monitor":"tv", "sofa":"couch"}
ARMS = ("native_stay", "review_stay", "native_stay_or_forward", "move_and_review",
        "review_first_then_native_forward")


def plan(runs):
    rows=[]
    for f,suffix in FOLDS.items():
        src=runs/("ch4_source_views_20261211_"+suffix)
        for row in map(json.loads,(src/"outcomes.jsonl").open()):
            uid=row["row_sha256"]
            if not row["acquired"]:
                rows.append(dict(fold=f,uid=uid,cued=False))
                continue
            for name in ("stay","forward"):
                branch=row["branches"][name]
                rows.append(dict(fold=f,uid=uid,cued=True,arm=name,achieved=branch["achieved"],
                                 has_box=bool(branch["detections"]),rgb_sha=branch["rgb_sha256"]))
    return dict(rows=rows,mechanism="Unconditional original red-contour verification of the already observed top box at source, compared with one real forward action. Non-cued sources, missing boxes, and unreached poses retained.",
                analysis="Exploratory nested within 3 released camera banks. Observe first, score independently against simulator instance data. Report native gate, unconditional review, and query-before-short-approach, reviews/actions/correct/zero-overlap separately.",
                selection="Every registered row at the source and the recorded one-step forward, no outcome selection. Only reached/nonempty top masks sent.",
                sha={f:digest(runs/("ch4_source_views_20261211_"+s)/"outcomes.jsonl") for f,s in FOLDS.items()},
                seed=173,arms=list(ARMS))


def collect(runs, library, helper_path, out):
    import fcntl
    commit=subprocess.check_output(["git","-C",str(library),"rev-parse","HEAD"],text=True).strip()
    if not commit.startswith("b93fcea"):
        raise ValueError("Use the released multi-seed native transport checkout")
    sys.path.insert(0,str(library))
    from expanded_reviews import HELPER_SHA, WIRE_SHA, NativeTransport, endpoint, load_helper
    from lockbox_top_reviews import verify_record
    from view_seed_stability import SeededTransport
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/"worker.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for name in ("reviews","requests","masks"):(out/name).mkdir(exist_ok=True)
    p=plan(runs)
    p.update(worker_sha=digest(Path(__file__)),transport_commit=commit)
    spec=out/"protocol.json"
    if spec.exists():
        if json.loads(spec.read_text())!=p:raise ValueError("Changed source enrollment")
    else:save(spec,p)
    if (out/"completed.json").exists():return
    helper=load_helper(helper_path,"source_review_native",HELPER_SHA)
    wire=load_helper(DEPLOYED/"vlm/server_wrapper.py","source_review_wire",WIRE_SHA)
    reviewer,parser=helper.native(DEPLOYED)
    reviewer.model=helper.MODEL
    reviewer.request_kwargs={"extra_body":{"chat_template_kwargs":{"enable_thinking":False}}}
    archives=sorted(a for a in runs.glob("ch4_*/requests") if a.parent!=out)
    tx=NativeTransport(helper,parser,"http://127.0.0.1:17660/v1",out/"requests",archives,
                       runs/"ch4_20261211_split/offline_qwen_serial.lock",False)
    tables={f:{r["row_sha256"]:r for r in map(json.loads,(runs/("ch4_source_views_20261211_"+s)/"outcomes.jsonl").open())}
            for f,s in FOLDS.items()}
    counts=Counter()
    for entry in p["rows"]:
        if not entry["cued"]:continue
        key=entry["uid"]
        arm=entry["arm"]
        fold=entry["fold"]
        src=runs/("ch4_source_views_20261211_"+FOLDS[fold])
        case=tables[fold][key]
        b=case["branches"][arm]
        lookup=dict(row_sha256=key,arm=arm,box_index=0,roles=["registered_source_or_one_forward"])
        dest=out/"reviews"/f"{fold}_{key}_{arm}.json"
        if dest.exists():
            outcome=json.loads(dest.read_text())
        else:
            reviewer.gpt_client=SimpleNamespace(chat=SimpleNamespace(completions=SeededTransport(tx,p["seed"])))
            if not b["achieved"]:
                outcome=dict(**lookup,status="unreached",rgb_sha256=b["rgb_sha256"])
            else:
                outcome=endpoint(lookup,case,src,reviewer,tx,ALIASES[case["category"]],wire,17662,out,False)
            outcome.update(fold=fold,seed=p["seed"])
            save(dest,outcome)
        if [outcome[k] for k in ("fold","row_sha256","arm","rgb_sha256","seed")]!=[fold,key,arm,b["rgb_sha256"],p["seed"]]:
            raise ValueError("Resumed record is from another camera")
        if outcome["status"] in ("reviewed","empty_mask"):
            verify_record(outcome,src,case,reviewer,helper,ALIASES[case["category"]],out/"requests",p["seed"])
        counts[outcome["status"]]+=1
    save(out/"completed.json",dict(counts=dict(counts),protocol_sha=digest(spec),model=helper.MODEL,revision=helper.REVISION))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("runs","library","helper","out"):p.add_argument(n,type=Path)
    a=p.parse_args()
    collect(a.runs,a.library,a.helper,a.out)
