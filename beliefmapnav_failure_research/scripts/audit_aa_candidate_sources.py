"""Independently validate and interpret an L trajectory, including the source masks of any withdrawn goal."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np

from aa_observer import DIGESTS
from build_episode_index import checksum
from screen_endpoints import STEP


RESET = {"comparison_reset","replacement_reset","blacklist_hit","attempt_limit","near_limit"}
CANCEL = {"blacklist_hit","attempt_limit","near_limit"}


def jsonl(path):
    with (gzip.open(path,"rt",encoding="utf-8") if path.suffix==".gz" else path.open(encoding="utf-8")) as stream:
        for line in stream:
            yield json.loads(line)


def stdout_steps(path):
    steps=[]
    with path.open("rb") as f:
        for lf,line in enumerate(f,1):
            raw=line.strip()
            if not raw.startswith(b"Step:"):
                continue
            m=STEP.fullmatch(raw)
            if not m or int(m[1])!=len(steps):
                raise ValueError(f"Invalid action sequence in {path} at line {lf}")
            steps.append((m[2].decode(),int(m[3]),lf))
    return steps


def verify_mask(root, record, pixels):
    if record["file"] is None:
        if record["reason"]!="snapshot_budget":
            raise ValueError("Missing mask without declared reason")
        return False
    digest=record["binary_sha256"]
    if record["file"]!=digest+".bin.z" or len(digest)!=64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Invalid snapshot identity")
    h,w=record["shape"]
    if not 0<h<=8192 or not 0<w<=8192:
        raise ValueError("Unexpected mask shape")
    raw=zlib.decompress((root/record["file"]).read_bytes())
    if len(raw)!=(h*w+7)//8 or hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError("Mask content mismatch")
    bits=np.unpackbits(np.frombuffer(raw,dtype=np.uint8),bitorder="big")
    if int(bits[:h*w].sum())!=pixels or np.any(bits[h*w:]):
        raise ValueError("Observer mask count or padding mismatch")
    return True


def historical_context(windows, uid, original):
    digest=hashlib.sha256(bytes(r["action"] for r in original)).hexdigest()
    frames={}
    for f in windows:
        for row in jsonl(f):
            if row.get("episode_uid")!=uid or "error" in row:
                continue
            if row["actions_sha256"]!=digest:
                raise ValueError("Semantic archive and historical action series disagree")
            for frame in row["frames"]:
                t=frame["step"]
                sem=frame["historical_semantics"]
                rec=None if sem is None else dict(target_pixels=sem["target_pixels"],
                                       instance_pixels=sem["instance_pixels"],total_pixels=sem["total_pixels"])
                if t in frames and frames[t] is not None and rec is not None and frames[t]!=rec:
                    raise ValueError("Conflicting certified historical frame")
                if t not in frames or rec is not None:
                    frames[t]=rec
    return frames


def analyse(trace, stdout, history_path, windows):
    rows=iter(jsonl(trace))
    header=next(rows)
    uid=header["uid"]
    if header["source_sha256"]!=DIGESTS or header["schema"]!=1:
        raise ValueError("Unknown observer source lineage")
    decisions=list(rows)
    printed=stdout_steps(stdout)
    if not decisions or len(decisions)!=len(printed):
        raise ValueError("Observer and original runner stdout length disagree")
    for t,(r,(mode,action,lf)) in enumerate(zip(decisions,printed)):
        if (r["t"],r["mode"],r["action"])!=(t,mode,action):
            raise ValueError(f"Observer and runner decision disagree at {t} (LF {lf})")
    histories=[r for r in jsonl(history_path) if r["episode_uid"]==uid]
    if len(histories)!=1:
        raise ValueError(f"Expected one historical trace for {uid}")
    hist=histories[0]["rows"]
    if any(r["policy_step"]!=t for t,r in enumerate(hist)):
        raise ValueError("Historical decision clock is discontinuous")
    prefix=0
    for current,old in zip(decisions,hist):
        if current["action"]!=old["action"]:
            break
        prefix+=1
    frames=historical_context(windows,uid,hist)
    historical_cancellations=[]
    for r in hist:
        hits=[e for e in r["events"] if e["event"]=="goal_invalidation"]
        if hits:
            historical_cancellations.append(dict(step=r["policy_step"],action=r["action"],mode=r["mode"],
                lf=[e["lf"] for e in hits],action_lf=r["action_line"],protocol_m=r["distance_m"]))
    def context(t):
        if t not in frames or frames[t] is None:
            return None
        return dict(historical=frames[t],all_prior_actions_equal=t<=prefix,
                    raw_L_RGB_equated_to_historical_semantic_sensor=False)

    mask_dir=trace.with_name(trace.name+".masks")
    sources,live,cancellations,selected={},Counter(),[],[]
    branch_counts=Counter()
    reset_pending=False
    for t,r in enumerate(decisions):
        lookup=None
        for e in r["events"]:
            k=e["kind"]
            branch_counts[k]+=1
            if k=="mask":
                sid=e["source"]
                if sid in sources:
                    raise ValueError("Repeated source ID")
                verified=verify_mask(mask_dir,e["mask"],e["pixels"])
                view=next(v for v in r["views"] if v["camera"]==e["camera"])
                sources[sid]=dict(source_id=sid,step=t,index=e["index"],label=e["label"],score=e["score"],
                    bbox_px=e["bbox_px"],mask_pixels=e["pixels"],mask=e["mask"],snapshot_verified=verified,
                    view=view,historical_frame_context=context(t),writes=[],prunes=[],resets=[])
            elif k=="append":
                sid=e["source"]
                if sid not in sources or e["before"]!=sum(live.values()) or e["after"]<=e["before"]:
                    raise ValueError("Invalid point-cloud append")
                live[sid]+=e["after"]-e["before"]
                sources[sid]["writes"].append(dict(step=t,rows=e["after"]-e["before"],trusted=e["trusted"],
                                        xyz_min=e["xyz_min"],xyz_max=e["xyz_max"]))
            elif k=="prune":
                if e["before"]!=sum(live.values()):
                    raise ValueError("Unexplained pre-pruning cloud count")
                for sid,n in e["removed"]:
                    if not 0<n<=live[sid]:
                        raise ValueError("Pruned source was not present")
                    live[sid]-=n
                    sources[sid]["prunes"].append(dict(step=t,rows=n,reason="update_explored_range_group"))
                if e["after"]!=sum(live.values()):
                    raise ValueError("Unexplained surviving cloud count")
            elif k=="lookup":
                if e["class_points"]!=sum(live.values()):
                    raise ValueError("Map availability disagrees with reconstructed source counts")
                lookup=e
                if e["goal"] is not None:
                    ids=e["source"]["source_ids"]
                    if not ids or any(i not in sources for i in ids):
                        raise ValueError("Selected coordinate has an untracked origin")
                    here=dict(step=t,source_ids=ids,origin_z_range=e["source"]["z_range"],xy=e["goal"])
                    selected.append(here)
            elif k in RESET:
                if reset_pending or e["before"]!=sum(live.values()):
                    raise ValueError("Unexplained cloud reset")
                reset_pending=True
                if k in CANCEL:
                    if lookup is None or e["best"]!=lookup["source"] or not np.allclose(e["goal"],lookup["goal"],atol=1e-5,rtol=1e-6):
                        raise ValueError("Reset target cannot be tied to lookup in same decision")
                    ids=e["best"]["source_ids"]
                    cancellations.append(dict(step=t,lf=printed[t][2],mode=r["mode"],action=r["action"],reason=k,
                        count_before_reset=e["counter"],attempts=e["attempts"],goal_xy=e["goal"],class_points_before=e["before"],
                        map_floor_at_lookup=lookup["floor"],source_ids=ids,
                        source_ages_steps=[t-sources[i]["step"] for i in ids],live_rows_at_reset={i:live[i] for i in ids},
                        proposed_z_range=e["best"]["z_range"],adjacent_historical_context=context(t),
                        physical_instance_id=None))
                for sid,n in live.items():
                    if n:
                        sources[sid]["resets"].append(dict(step=t,rows=n,reason=k))
            elif k=="reset_done":
                if not reset_pending:
                    raise ValueError("Reset completed without an observed reason")
                reset_pending=False
                live.clear()
            elif k in ("vqa","association_empty","offset_gate","write_pass","projection_empty","projection_too_near"):
                sources[e["source"]].setdefault("processing",[]).append({key:v for key,v in e.items() if key!="source"})
        if reset_pending:
            raise ValueError("Reset did not complete in the same cycle")
    for c in cancellations:
        t=c["step"]
        entry=next((r for r in decisions[t+1:] if r["mode"]=="navigate"),None)
        c["next_navigate_step"]=entry["t"] if entry else None
        c["after_reset_same_step_goal"]=decisions[t]["goal_after"]
        c["action_prefix_equal_before_event"]=t<=prefix
        c["verified_source_masks"]=all(sources[i]["snapshot_verified"] for i in c["source_ids"])
    summary=dict(uid=uid,steps=len(decisions),original_steps=len(hist),initial_equal_action_count=prefix,
        original_terminal=[hist[-1]["mode"],hist[-1]["action"]],L_terminal=[decisions[-1]["mode"],decisions[-1]["action"]],
        distinct_masks=len(sources),mask_snapshots_verified=sum(s["snapshot_verified"] for s in sources.values()),
        branch_counts=branch_counts,original_printed_invalidation=historical_cancellations,L_withdrawals=cancellations,
        historical_gt_covered_steps=sorted(t for t,v in frames.items() if v is not None),
        historical_gt_unknown_steps=sorted(t for t,v in frames.items() if v is None),
        interpretation="Source IDs denote segmentations, not physical instances. The historical renderer saved per-frame counts, "
             "not pixel-level masks. Equal prior actions alone do not certify current mask-to-instance overlap. "
             "To confirm identity, align L source-frame RGB and pose, then intersect the verified binary mask with a semantic label image.",
        sha256={str(p):checksum(p) for p in [trace,stdout,history_path,*windows,Path(__file__)]})
    return summary,sources,selected


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for label in ("L_trace","L_stdout","historical_timeline","out"):
        p.add_argument(label,type=Path)
    p.add_argument("--historical-windows",type=Path,nargs="*",default=[])
    a=p.parse_args()
    summary,sources,selected=analyse(a.L_trace,a.L_stdout,a.historical_timeline,a.historical_windows)
    a.out.mkdir(exist_ok=False)
    for name,data in (("summary.json",summary),("sources.json",list(sources.values())),("selected.json",selected)):
        (a.out/name).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:summary[k] for k in ("uid","steps","initial_equal_action_count","distinct_masks","L_withdrawals")}))


if __name__=="__main__":
    main()
