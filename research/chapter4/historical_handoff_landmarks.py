"""Measure natural time from a source-located accepted mask to an actionable target in 2,000 original episodes."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path

from source_pair import digest, save


RETURNS = {"vqa_normal_return", "vqa_selected_return"}
MASKS = {"normal_mask_before_offset_gate", "selected_mask_after_offset_gate"}
QUERIES = {"map_post_true", "map_post_false"}


def accepted_writes(step):
    """A marker linked to a Qwen return in the same target attempt witnesses passage through native parsing."""
    reviewed = None
    pending = None
    result = []
    for event in sorted(step["events"], key=lambda e: e["lf"]):
        name = event["event"]
        if name in RETURNS:
            reviewed = event["lf"]
            pending = None
        elif name in {"vqa_reject", "selected_detection_index", "vqa_color_return"}:
            reviewed = pending = None
        elif name in MASKS:
            pending = None
            if reviewed is not None:
                pending = dict(review_return_lf=reviewed, mask_lf=event["lf"], marker=name,
                               post="no_print", post_lf=None)
                result.append(pending)
            reviewed = None
        elif name in QUERIES:
            if pending is not None:
                pending.update(post=name, post_lf=event["lf"])
            pending = None
    return result


def first_after(rows, t, criterion):
    return next((q["policy_step"] for q in rows[t:] if criterion(q)), None)


def timeline(row, meta):
    steps = row["rows"]
    if [s["policy_step"] for s in steps] != list(range(int(meta["action_print_count"]))):
        raise ValueError("Historical steps are not contiguous: " + row["episode_uid"])
    metrics = json.loads(meta["metrics_json"])
    basic = dict(uid=row["episode_uid"], scene=meta["scene_id"], category=meta["target_category"],
                 version=meta["policy_sha256"] if meta["policy_sha256"] != "unknown" else
                 "inferred:"+meta["policy_sha256_inferred"], success=int(metrics["success"]),
                 spl=metrics["spl"], initial_geodesic_m=meta["initial_geodesic_distance"],
                 steps=len(steps), failure=meta["failure_reason"], stdout=row["stdout_path"],
                 stop_called=metrics.get("stop_called"), last_action=steps[-1]["action"])
    accepted=[]
    for s in steps:
        for attempt in accepted_writes(s):
            accepted.append(dict(attempt,t=s["policy_step"],action_lf=s["action_line"],mode=s["mode"]))
    result=dict(basic,accepted_attempts=len(accepted),first=None,first_empty=None)
    for field, event in (("first",next(iter(accepted),None)),
                         ("first_empty",next((a for a in accepted if a["post"]=="map_post_false"),None))):
        if event is None:continue
        t=event["t"]
        # If two masks are checked in one cycle, require an actual later log line.
        after = event["post_lf"] or event["mask_lf"]
        next_true=next((dict(t=s["policy_step"],lf=e["lf"]) for s in steps[t:] for e in s["events"]
                        if e["event"]=="map_post_true" and e["lf"]>=after),None)
        nav=first_after(steps,t,lambda s:s["mode"]=="navigate")
        stop=first_after(steps,t,lambda s:s["action"]==0)
        legal=first_after(steps,t,lambda s:s["distance_m"] is not None and s["distance_m"]<.1)
        result[field]=dict(event,actions_remaining=len(steps)-1-t,map_true=next_true,navigate=nav,
                           stop_action=stop,legal_position=legal,current_distance_m=steps[t]["distance_m"],
                           same_t_prior_navigation=any(s["mode"]=="navigate" for s in steps[:t]))
    return result


def run(master, timeline_path, out):
    with master.open(encoding="utf-8-sig", newline="") as f:
        meta={r["episode_uid"]:r for r in csv.DictReader(f)}
    out.mkdir(parents=True, exist_ok=False)
    save(out/"protocol.json",dict(master_sha=digest(master),timeline_sha=digest(timeline_path),
         code_sha=digest(Path(__file__)),cutoffs=[1,3,6,12,25],first="First return followed by a processing marker, before another return/rejection/mask; optional first later returned-empty condition.",
         event_scope="Class-level stdout only, legal distance to any annotated viewpoint. No inference about current-instance identity or causes of empty cloud. First observed accepted mask misses silent, unreviewed or disambiguation-only cases."))
    counts=defaultdict(Counter)
    seen=set()
    with gzip.open(timeline_path,"rt") as stream,(out/"episodes.jsonl").open("x") as dest:
        for line in stream:
            block=json.loads(line)
            uid=block["episode_uid"]
            if uid in seen:raise ValueError("Duplicate historical row")
            seen.add(uid)
            row=timeline(block,meta[uid])
            dest.write(json.dumps(row,allow_nan=False)+"\n")
            for field in ("first","first_empty"):
                event=row[field]
                group=event["post"] if event else "not_observed"
                for axis in ("all","success" if row["success"] else "failure","version="+row["version"],
                             "category="+row["category"]):
                    ctr=counts[(field,group,axis)]
                    ctr["episodes"]+=1
                    ctr["success"]+=row["success"]
                    if event is None:continue
                    ctr["legal_at_event"]+=event["current_distance_m"] is not None and event["current_distance_m"]<.1
                    ctr["nav_previously"]+=event["same_t_prior_navigation"]
                    for k in ("map_true","navigate","stop_action","legal_position"):
                        when=event[k]
                        if isinstance(when,dict):when=when["t"]
                        if when is not None:
                            delta=when-event["t"]
                            ctr[k+"_ever"]+=1
                            for n in (1,3,6,12,25):ctr[k+"_by_"+str(n)]+=delta<=n
                        for n in (1,3,6,12,25):
                            ctr[k+"_insufficient_followup_"+str(n)]+=when is None and event["actions_remaining"]<n
    if seen!=set(meta):raise ValueError("Timeline does not cover master")
    save(out/"summary.json",dict(total=len(seen),counts=[dict(field=f,group=g,axis=a,counts=dict(c))
         for (f,g,a),c in sorted(counts.items())],table_sha=digest(out/"episodes.jsonl")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("master","timeline","out"):p.add_argument(name,type=Path)
    a=p.parse_args()
    run(a.master,a.timeline,a.out)
