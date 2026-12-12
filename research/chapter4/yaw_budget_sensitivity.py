"""Compute real, one-direction scan and original-prefix visibility under an equal remaining budget."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
from score_route_visibility import present
from source_pair import digest,save


def run(source,out):
    plan=json.loads((source/"design.json").read_text())
    if len(plan["rows"])!=119 or not (source/"complete.json").exists():
        raise ValueError("Incomplete physical views")
    out.mkdir(parents=True,exist_ok=False)
    save(out/"design.json",dict(source=digest(source/"design.json"),code=digest(Path(__file__)),
        scope="Budget sensitivity after the main results. Use only the physically executed clockwise turns, which have observed poses; do not equate a counterclockwise trajectory with indices from the original clockwise sweep. Exclude from each matched-budget comparison any episode ending the natural route before the required number of actions. Positive means at least 1% of the 640x480 image belongs to a single legal instance at any frame in that prefix; repeat with one pixel. Neither ground-truth selection of a yaw nor stopping at the first true pixel is an online action rule."))
    stats=defaultdict(Counter)
    rows=[]
    for i,c in enumerate(plan["rows"]):
        uid=c["uid"]
        q=json.loads((source/f"{i:03d}_{uid.replace(':','_')}.json").read_text())
        for k in (1,2,3,6,11):
            for th in (1,3072):
                keys=[f"{q['role']}/{suffix}/actions{k}/pixels{th}" for suffix in ("all",str(q["stratum"]))]
                if q["status"]!="observed":
                    for key in keys: stats[key]["unbound"]+=1
                    continue
                if len(q["ordinary"])<k:
                    for key in keys: stats[key]["ordinary_ended_or_truncated"]+=1
                    continue
                s=q["yaw"][:1]
                arms={arm:present(frames,th,q["complete_inventory"]) for arm,frames in
                       (("source",s),("turn",q["yaw"][:k+1]),("ordinary",s+q["ordinary"][:k]))}
                if any(x is None for x in arms.values()):
                    for key in keys:stats[key]["unknown_inventory"]+=1
                    continue
                rows.append(dict(uid=uid,role=q["role"],stratum=q["stratum"],k=k,threshold=th,**arms))
                for key in keys:
                    n=stats[key]
                    n["paired"]+=1
                    for arm,val in arms.items():
                        n[arm]+=int(val)
                    n["turn_only"]+=int(arms["turn"] and not arms["ordinary"])
                    n["ordinary_only"]+=int(arms["ordinary"] and not arms["turn"])
                    n["turn_gain_over_source"]+=int(arms["turn"] and not arms["source"])
                    n["ordinary_gain_over_source"]+=int(arms["ordinary"] and not arms["source"])
    save(out/"paired.json",rows)
    save(out/"summary.json",dict(counts=stats,registered=len(plan["rows"])))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.source,a.out)
