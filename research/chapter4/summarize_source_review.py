"""Summarize six-view Qwen diagnostics by episode and retain zero-detector episodes."""
import argparse
import hashlib
import json
import statistics
from collections import Counter,defaultdict
from pathlib import Path


def counts(rows):
    queried=[r for r in rows if r["status"]=="reviewed"]
    yes=[r for r in queried if r["parsed"]=="yes" and r["parse_ok"]]
    matched=[r for r in queried if r["endpoint_legal_instance"] is not None]
    any_overlap=[r for r in queried if r["best_legal_iou"]>0]
    exact_src=[r for r in queried if r["same_source_legal"] is True]
    return dict(candidates=len(rows),reviewed=len(queried),positive=len(yes),
                unique_requests=len({r["request_sha256"] for r in queried}),
                legal_matched=len(matched),positive_legal=sum(r["endpoint_legal_instance"] is not None for r in yes),
                same_labelled_source=len(exact_src),positive_same=sum(r["same_source_legal"] is True for r in yes),
                positive_other_legal=sum(r["same_source_legal"] is False and r["endpoint_legal_instance"] is not None for r in yes),
                positive_unresolved_source=sum(r["same_source_legal"] is None for r in yes),
                zero_overlap=len(queried)-len(any_overlap),positive_zero_overlap=sum(r["best_legal_iou"]==0 for r in yes),
                positive_partial=sum(0<r["best_legal_iou"]<.5 for r in yes),
                positive_no_legal_pixels=sum(max(r["legal_pixels"].values(),default=0)==0 for r in yes))


def summarize(root):
    rows=[json.loads(l) for l in (root/"reviews.jsonl").read_text().splitlines()]
    by_fold={}
    all_branches=("stay","left","right","forward","diagonal_left","diagonal_right")
    src=[r for r in rows if r["study"]=="complete_six_plans"]
    for fold in ("fit","development"):
        batch=[r for r in src if r["fold"]==fold]
        episodes=defaultdict(dict)
        for r in batch:
            if r["branch"] in episodes[r["row_sha256"]]:
                raise ValueError("Repeated decision branch")
            episodes[r["row_sha256"]][r["branch"]]=r
        if len(episodes)!={"fit":32,"development":16}[fold] or any(
                set(x)!=set(all_branches) for x in episodes.values()):
            raise ValueError("Missing source episode or branch")
        options={}
        for gate in ["at_or_above_080","including_forced_below_080"]:
            sets={}
            for name,keep in [("stay",["stay"]),("stay_or_forward",["stay","forward"]),("all_six",all_branches)]:
                positive=set()
                legal=set()
                same=set()
                zero_overlap=set()
                detector_legal=set()
                for uid,branches in episodes.items():
                    for k in keep:
                        row=branches[k]
                        if row["status"]!="reviewed" or not row["achieved"]:
                            continue
                        if gate=="at_or_above_080" and row["confidence"]<.8:
                            continue
                        if row["endpoint_legal_instance"] is not None:
                            detector_legal.add(uid)
                        if row["parsed"]!="yes" or not row["parse_ok"]:
                            continue
                        positive.add(uid)
                        if row["endpoint_legal_instance"] is not None:
                            legal.add(uid)
                        if row["same_source_legal"] is True:
                            same.add(uid)
                        if row["best_legal_iou"]==0:
                            zero_overlap.add(uid)
                sets[name]=dict(positive=positive,legal=legal,same=same,
                                zero_overlap=zero_overlap,before_review_legal=detector_legal)
            options[gate]={k:{measure:len(uids) for measure,uids in observations.items()}
                           for k,observations in sets.items()}
            options[gate]["all_six_additional_over_stay_forward"]={
                measure:len(sets["all_six"][measure]-sets["stay_or_forward"][measure])
                for measure in sets["all_six"]}
        by_fold[fold]=dict(episodes=len(episodes),cues=sum(x["stay"]["source_acquired"] for x in episodes.values()),
            denominator_branches=len(batch),status_counts=Counter(r["status"] for r in batch),
            reached_reviewed=counts([r for r in batch if r.get("achieved") is True]),
            reached_high=counts([r for r in batch if r.get("achieved") and r.get("confidence",0)>=.8]),
            reached_weak=counts([r for r in batch if r.get("achieved") and 0<r.get("confidence",0)<.8]),
            endpoint_opportunities=options)
    requests=[json.loads(f.read_text()) for f in (root/"requests").glob("*.json")]
    lat=[r["latency_s"] for r in requests]
    return dict(folds=by_fold,reviewed_rows_total=sum(r["status"]=="reviewed" for r in rows),
                unique_http_responses=len(requests),median_request_seconds=statistics.median(lat) if lat else None,
                public_response_fingerprint_count=len({r["request_sha256"] for r in requests}),
                outcome_sha256=hashlib.sha256((root/"reviews.jsonl").read_bytes()).hexdigest(),
                interpretation="Per-episode opportunities across alternate branches are retrospective upper bounds for the tested poses. Same-instance requires IoU >=.50 at source and end. Zero overlap flags review of a mask with no pixel overlap with any annotated legal target. Other legal instances can also satisfy ObjectNav. Study measures verification, not policy STOP.")


def examples(root, dest):
    import cv2
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    if dest.exists() or dest.with_suffix(".json").exists():
        raise FileExistsError(dest)
    src=[json.loads(l) for l in (root/"reviews.jsonl").read_text().splitlines()]
    visible=defaultdict(list)
    for r in src:
        if r["study"]!="complete_six_plans" or r["status"]!="reviewed" or not r["achieved"]:
            continue
        legal=r["endpoint_legal_instance"] is not None
        zero=r["best_legal_iou"]==0
        if not (legal or zero):
            continue
        state=("high" if r["confidence"]>=.8 else "weak",r["parsed"],"legal >= .50" if legal else "zero IoU")
        visible[state].append(r)
    groups=sorted(visible)
    image=Image.new("RGB",(800,352*((len(groups)+1)//2)),"white")
    draw=ImageDraw.Draw(image)
    try:
        font=ImageFont.truetype("DejaVuSans.ttf",14)
    except OSError:
        font=ImageFont.load_default()
    chosen=[]
    for i,key in enumerate(groups):
        row=min(visible[key],key=lambda r:(r["request_sha256"],r["scene"],r["branch"]))
        bgr=cv2.imread(row["rgb_path"])
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        with np.load(row["mask_path"]) as d:
            mask=d["predicted_mask"].astype(np.uint8)
        contours,_=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
        overlay=cv2.drawContours(rgb.copy(),contours,-1,(255,0,0),2)
        if hashlib.sha256(overlay.tobytes()).hexdigest()!=row["annotated_rgb_sha256"]:
            raise ValueError("Example does not match reviewed RGB")
        x,y=400*(i%2),352*(i//2)
        image.paste(Image.fromarray(overlay).resize((400,300)),(x,y))
        draw.text((x+6,y+303),f"{key[0]} / Qwen {key[1]} / {key[2]} | {row['object_phrase']} | {row['confidence']:.3f}",font=font,fill="black")
        draw.text((x+6,y+326),f"{row['scene']}[{row['row_index']}] {row['branch']}  mask IoU {row['best_legal_iou']:.2f}",font=font,fill="black")
        chosen.append(dict(stratum=key,eligible=len(visible[key]),request_sha256=row["request_sha256"],
                           row_sha256=row["row_sha256"],branch=row["branch"]))
    with dest.open("xb") as f:
        image.save(f,format="JPEG",quality=93)
    with dest.with_suffix(".json").open("x") as f:
        json.dump(chosen,f,indent=2)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--examples",type=Path,help="Optional untracked JPEG of one fixed-hash example per stratum.")
    args=p.parse_args()
    d=summarize(args.root)
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(d,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    if args.examples:
        examples(args.root,args.examples)
