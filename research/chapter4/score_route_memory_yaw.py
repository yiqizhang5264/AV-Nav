"""Evaluate the past-only directions at their real reached cameras, retaining losses and missing controls."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import time
from score_route_visibility import mask_role,present
from source_pair import digest,save


def outcome(view,complete):
    det=view["detection"]
    top=det.get("top")
    inst=next((z["instance"] for z in top["legal"] if z["iou"]>=.5),None) if top else None
    role=mask_role(det,complete)
    return dict(visibility=present([view],3072,complete),role=role,instance=inst,
                matched=role in ("strong_matched","weak_matched"),strong=role=="strong_matched",
                incorrect=role=="zero",early=view["earlier_terminal"])


def run(source,registration,out):
    out.mkdir(parents=True,exist_ok=False)
    plan=json.loads((registration/"design.json").read_text())
    save(out/"design.json",dict(code=digest(Path(__file__)),method=digest(source/"design.json"),
         scope="Compare sealed current, latest and historical projected support scores, measured at the commanded camera. Record 1% visible pixels and strong top-mask overlap with a legal instance, same-instance retention at sources with an IoU >=.5 match, and full versus incomplete inventories. Equal-cost ordinary comparisons include only physically achieved controls; missing controls and zero-movement arms reported. Count both gains and losses relative to staying and ordinary continuation. Case-conditioned mechanism outcomes only."))
    while not (source/"complete.json").exists():time.sleep(5)
    stats=defaultdict(Counter);rows=[]
    for i,c in enumerate(plan["rows"]):
        uid=c["uid"];name=f"{i:03d}_{uid.replace(':','_')}.json"
        q=json.loads((source/name).read_text())
        entry=dict(uid=uid,cohort=c["role"],status=q["status"])
        if q["status"]=="bound":
            choice=source/"choices"/name
            frozen=json.loads(choice.read_text())
            if digest(choice)!=q["choice_sha"] or frozen["actions"]!=q["actions"]:
                raise ValueError("Choices did not match pre-action record")
            scored={k:outcome(v,q["complete"]) for k,v in q["endpoints"].items()}
            stay=scored["yaw0"]
            entry.update(actions=q["actions"],outcomes=scored,cues=len(frozen["cues"]))
            for arm,k in q["actions"].items():
                end=scored["yaw"+str(k)];control=scored["ordinary"+str(abs(k))]
                for group in (q["role"],q["role"]+"/stratum"+str(q["stratum"])):
                    m=stats[group+"/"+arm]
                    m["bound"]+=1;m["commanded_actions"]+=abs(k);m["moved"]+=int(k!=0)
                    m["source_no_measured_history"]+=int(not frozen["cues"])
                    m["endpoint/"+end["role"]]+=1
                    if stay["instance"] is not None:
                        m["original_mask_matched"]+=1
                        m["same_instance_retained"]+=int(end["instance"]==stay["instance"])
                    for ref,baseline in (("stay",stay),("ordinary",control)):
                        if baseline["early"]:
                            m["missing_"+ref]+=1
                            continue
                        for metric in ("visibility","strong","matched","incorrect"):
                            if metric=="incorrect" and not q["complete"]:
                                continue
                            if metric in ("strong","matched") and (end["role"]=="partial_or_unknown"
                                                                   or baseline["role"]=="partial_or_unknown") and not q["complete"]:
                                continue
                            a,b=end[metric],baseline[metric]
                            if a is None or b is None:
                                continue
                            n=ref+"/"+metric
                            m[n+"/n"]+=1;m[n+"/gain"]+=int(a and not b);m[n+"/loss"]+=int(b and not a)
        rows.append(entry)
    save(out/"rows.json",rows)
    save(out/"summary.json",dict(registered=len(rows),status=Counter(q["status"] for q in rows),metrics=stats))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("source","registration","out"):
        p.add_argument(n,type=Path)
    a=p.parse_args();run(a.source,a.registration,a.out)
