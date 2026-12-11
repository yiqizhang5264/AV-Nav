"""Count original Qwen confirmation on already actuated, hash-matched relay and framing choices."""
import argparse
from collections import Counter
import json
from pathlib import Path

from relay_attained_oracle import BUDGETS
from ray_relay_evaluate import ARMS,keyed
from voxel_context_source import digest,put


def metrics(view,source_id):
    reached=view["achieved"]
    same=view["source_relative_identity"]=="same_legal"
    yes=view["force_review_accepted"]
    native=view["native_accepted"]
    near=view["near_surface"]
    enough=source_id is not None and 2*near["legal_measurable_pixels"].get(str(source_id),0)>=max(200,near["eroded_pixels"])
    return dict(captured=1,reached=int(reached),actions=len(view["commands"]),verified_at_native_gate=int(native and same),
        weak_forced_verified=int(yes and not native and same),native_verified_reliable=int(native and same and enough),
        native_accepted_zero=int(native and view["source_relative_identity"]=="no_legal_overlap"),
        native_accepted_partial_or_unknown=int(native and view["accepted_ambiguous"]),
        weak_forced_accepted_zero=int(yes and not native and view["accepted_zero_legal_overlap"]),
        native_other_legal=int(native and view["accepted_other_or_new_legal"]),review_called=view["actual_review"])


def run(base,nav,framing,out):
    joined=base/"evidence"
    evidence=json.loads((joined/"complete.json").read_text())
    path=joined/"view_evidence.jsonl"
    primary=json.loads((nav/"summary.json").read_text())
    if digest(path.read_bytes())!=evidence["sha"] or (evidence["choices_sha"],evidence["render_sha"])!=(primary["shared_choices"],primary["observed_endpoints"]):
        raise ValueError("Join between prior actions and the completed confirmation is invalid")
    verified=keyed(path)
    seal=json.loads((framing/"seal.json").read_text())
    f=framing/"choices.json"
    if digest(f.read_bytes())!=seal["choices"]:raise ValueError("Source framing choice changed")
    shadow={r["uid"]:r for r in json.loads(f.read_text())}
    rows=json.loads((nav/"rows.json").read_text())
    if len(rows)!=180 or set(verified)!=set(shadow) or set(verified)!={r["uid"] for r in rows}:
        raise ValueError("Mismatched starts")
    summary={s:Counter() for s in (*ARMS,"strive_gate")}
    budgeted={str(b):Counter() for b in BUDGETS}
    output=[]
    for r in rows:
        if r["status"]!="weak":continue
        uid=r["uid"];v=verified[uid]
        points={name:metrics(view,r["source_id"]) for name,view in v["views"].items()}
        arms={arm:v["controls"]["relay/"+arm] for arm in ARMS}
        commands=shadow[uid]["choice"]["commands"]
        arms["strive_gate"]=next((n for n,view in v["views"].items() if view["commands"]==commands),None)
        for arm, name in arms.items():
            summary[arm].update(points[name] if name is not None else {"uncaptured":1})
        ref=points[arms["relay_stay"]]
        for b in BUDGETS:
            feasible=[p for p in points.values() if b is None or p["actions"]<=b]
            s=budgeted[str(b)]
            if r["source_group"]=="legal":
                s["source_legal"]+=1
                for k in ("verified_at_native_gate","native_verified_reliable","weak_forced_verified"):
                    can=any(p[k] for p in feasible)
                    s[k+"_observed_possible"]+=can
                    s[k+"_beyond_stay"]+=can and not ref[k]
        output.append(dict(uid=uid,scene=v["scene"],row_index=v["row_index"],category=v["category"],source_group=r["source_group"],
                           selected=arms,views=points))
    out.mkdir(parents=True,exist_ok=False)
    put(out/"rows.json",output)
    put(out/"summary.json",dict(n=180,weak=len(output),counts=summary,budgeted=budgeted,
        joined=evidence,framing=seal["choices"]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("base","nav","framing","out"):p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args();run(a.base,a.nav,a.framing,a.out)
