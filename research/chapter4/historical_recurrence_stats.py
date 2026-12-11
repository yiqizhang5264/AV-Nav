"""Describe native exposure, detector recurrence, competing state transitions and equal-action camera branches."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path


def read(path):return json.loads(path.read_bytes())


def same(boxes,sid,strong):
    return any(b["confidence"]>=(.8 if strong else 0) and
               any(g["mask_iou"]>=.5 and (sid is None or g["instance"]==sid) for g in b["legal"]) for b in boxes)


def state(row,t,h,sid):
    end=min(t+h,len(row["actions"])-1)
    sequence=range(t+1,end+1)
    got=[(u,row["observations"].get(str(u),{})) for u in sequence]
    known=[(u,x) for u,x in got if "detections" in x]
    found=[u-t for u,x in known if same(x["detections"],sid,False)]
    strong=[u-t for u,x in known if same(x["detections"],sid,True)]
    endmode={m:next((u-t for u in sequence if row["actions"][u][0]==m),None) for m in ["navigate"]}
    endmode["stop"]=next((u-t for u in sequence if row["actions"][u][1]==0),None)
    complete=(end-t==h and len(known)==h)
    return dict(at_risk=h,actual=end-t,tagged=len(known),full_window=complete,
                truncated=(end-t<h),uncertain_photo=(len(known)!=end-t),
                any_reobservation=bool(found),first_reobservation=min(found,default=None),
                strong=bool(strong),first_strong=min(strong,default=None),
                strong_on_exact_step=h in strong,any_on_exact_step=h in found,
                entered_navigate=endmode["navigate"],issued_stop=endmode["stop"])


def episode(row,selection):
    actions=row["actions"];ordinary=set(row["explore"])
    obs=row.get("observations",{})
    out=dict(uid=row["uid"],category=row["category"],n_actions=len(actions),n_explore=len(ordinary),
             observed_explore=0,detector_counts=row.get("ordinary_service_counts",{}),
             map_complete=row.get("goal_map",{}).get("complete"),rates={},src=[],fork=None)
    risk={}
    for t in sorted(ordinary):
        frame=obs.get(str(t),{})
        if "detections" not in frame:continue
        out["observed_explore"]+=1
        boxes=frame["detections"]
        if not boxes:continue
        b=boxes[0]
        hit=frame.get("top_sid")
        item=dict(t=t,rgb=frame["rgb_sha"],conf=b["confidence"],role=frame["top_role"],sid=hit,
                  strong=b["confidence"]>=.8,all_boxes=len(boxes),windows={})
        if hit is not None:
            item["windows"]={h:state(row,t,h,hit) for h in [1,3,6]}
        out["src"].append(item)
    first=out["src"][0]["t"] if out["src"] else None
    for lo,hi in [(0,50),(50,100),(100,200),(200,300),(300,400),(400,500)]:
        within=sorted(t for t in ordinary if lo<=t<hi)
        b=[x for x in out["src"] if lo<=x["t"]<hi]
        risk[str(lo)]=dict(alive_at_start=lo<len(actions),exploring_at_start=lo in ordinary,ever_explored=bool(within),
           at_risk_first_cue=bool(within and (first is None or first>=lo)),new_first_cue=first is not None and lo<=first<hi,
           examine=len(within),bound=sum("detections" in obs.get(str(t),{}) for t in within),cue_frames=len(b),any_cue=bool(b))
    out["rates"]=risk
    branch=row.get("branch")
    if branch:
        t=branch["t"];src=obs[str(t)];sid=src.get("top_sid")
        comparison={}
        for name,trajectory in row["branch_trace"].items():
            total=len(trajectory)
            scopes={}
            for scope,id_ in [("any_valid_legal",None),("same_source",sid)]:
                if scope=="same_source" and id_ is None:continue
                reached=True;events=[]
                for i,step in enumerate(trajectory,1):
                    reached=reached and step["achieved"]
                    if reached and same(step["detections"],id_,True):events.append(i)
                actual=state(row,t,total,id_)
                scopes[scope]=dict(source_strong=same(src["detections"],id_,True),achieved=reached,
                                   controlled_hits=events,ordinary=actual,only_controlled=bool(events and not actual["strong"] and actual["full_window"]),
                                   only_ordinary=bool(not events and actual["strong"]))
            comparison[name]=dict(cost=total,scopes=scopes)
        choice=selection.get(row["uid"],{}).get("choices",{});out["fork"]=dict(t=t,role=src["top_role"],sid=sid,
                     p=src["detections"][0]["confidence"],selections=choice,comparisons=comparison)
    return out


def events(episodes,key):
    result=[]
    for ep in episodes:
        seen=set()
        for ev in ep["src"]:
            if ev["sid"] is None or ev["strong"]!=(key=="strong_true"):continue
            first=ev["sid"] not in seen;seen.add(ev["sid"])
            result.append((ev,first))
    return result


def cohort(episodes):
    counts=Counter();roles=Counter();risks=defaultdict(Counter)
    for ep in episodes:
        counts["episodes"]+=1;counts["with_ordinary"]+=ep["n_explore"]>0
        counts["native_actions"]+=ep["n_actions"];counts["ordinary_actions"]+=ep["n_explore"]
        counts["bound_ordinary"]+=ep["observed_explore"];counts["with_cue"]+=bool(ep["src"])
        counts["no_cue_with_observed_ordinary"]+=ep["observed_explore"]>0 and not ep["src"]
        counts["with_verified_top"]+=any(x["sid"] is not None for x in ep["src"])
        counts["distinct_cue_rgb_within_episode"]+=len({x["rgb"] for x in ep["src"]})
        counts["opportunities_with_branches"]+=ep["fork"] is not None
        for x in ep["src"]:
            counts["cue_frames"]+=1;counts["all_proposals_within_ordinary"]+=x["all_boxes"]
            counts["high_frames" if x["strong"] else "low_frames"]+=1
            roles[x["role"]]+=1
        for k,c in ep["detector_counts"].items():counts["service_"+k]+=c
        for k,group in ep["rates"].items():risks[k].update(group)
    rec={}
    for key in ["weak_true","strong_true"]:
        seen=events(episodes,key)
        for scope,batch in [("all_bound_top",seen),("first_per_instance_in_episode",[(f,b) for f,b in seen if b])]:
            summary={}
            for h in (1,3,6):
                gg=[s["windows"][h] for s,_ in batch]
                flags=("full_window","truncated","uncertain_photo","any_reobservation","strong","strong_on_exact_step","any_on_exact_step")
                summary[h]=dict(n=len(gg),**{k:sum(e[k] for e in gg) for k in flags},
                      full_window_any=sum(e["full_window"] and e["any_reobservation"] for e in gg),
                      full_window_strong=sum(e["full_window"] and e["strong"] for e in gg),
                      unbound_or_tail_unconfirmed=sum(not e["full_window"] and not e["strong"] for e in gg),
                      entered_navigate=sum(e["entered_navigate"] is not None for e in gg),stop=sum(e["issued_stop"] is not None for e in gg),
                      navigate_before_first_strong=sum(e["entered_navigate"] is not None and (e["first_strong"] is None or e["entered_navigate"]<e["first_strong"]) for e in gg),
                      stop_before_first_strong=sum(e["issued_stop"] is not None and (e["first_strong"] is None or e["issued_stop"]<e["first_strong"]) for e in gg))
            rec[key+"_"+scope]=summary
    return dict(counts=counts,top_roles=roles,late_risks=risks,recurrence=rec)


def main(a):
    p=read(a.run/"protocol.json");uids=p["uids"]
    if read(a.run/"complete.json")["total"]!=len(uids):raise ValueError("Incomplete cohort")
    prediction=read(a.prediction)
    if prediction["total"]!=len(uids) or prediction["registration_sha"]!=p["registered"]:raise ValueError("Unmatched prediction cohort")
    rows=[episode(read(a.run/(uid.replace(":","_"))/"trajectory.json"),prediction["rows"]) for uid in uids]
    out=dict(original20=cohort(rows),independent19=cohort([x for x in rows if x["uid"]!="TEEsavR23oF:0"]),
             prediction_sha=sha256(a.prediction.read_bytes()).hexdigest(),rows=rows)
    with a.output.open("x") as f:json.dump(out,f,indent=2,allow_nan=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("run","prediction","output"):p.add_argument(k,type=Path)
    main(p.parse_args())
