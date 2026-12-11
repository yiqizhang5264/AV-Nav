"""Identify which information is needed to stop usefully at a physically bound accepted-mask landmark."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import numpy as np
from source_pair import digest,save


def aggregate(rows,group):
    subset=[r for r in rows if r["group"]==group]
    by=defaultdict(list)
    for r in subset:by[r["scene"]].append(r)
    scenes=sorted(by);rng=np.random.default_rng(281)
    resamples=rng.integers(len(scenes),size=(3000,len(scenes)))
    out={}
    for rule in subset[0]["decisions"]:
        counts=Counter();effects=[]
        for scene in scenes:
            base=by[scene];ds=dp=0.
            for q in base:
                stop=q["decisions"][rule];y=q["original_success"];sy=q["stop"]["success"] if stop else y
                sp=q["stop"]["spl"] if stop else q["original_spl"]
                counts.update({"n":1,"forced_stops":int(stop),f"{int(y)}->{int(sy)}":1})
                ds+=sy-y;dp+=sp-q["original_spl"]
            effects.append([ds,dp,len(base)])
        vals=np.asarray(effects);total=vals.sum(axis=0);boot=vals[resamples].sum(axis=1)
        scores={k:dict(mean=float(total[j]/total[2]),scene_cluster95=np.quantile(boot[:,j]/boot[:,2],[.025,.975]).tolist()) for j,k in enumerate(["delta_sr","delta_spl"])}
        out[rule]=dict(counts=counts,**scores)
    return out


def run(a):
    a.out.mkdir(exist_ok=False,parents=True)
    regs=json.loads((a.landmarks/"plan.json").read_text())
    save(a.out/"design.json",dict(code=digest(Path(__file__)),measure=digest(a.stop/"summary.json"),
        camera=digest(a.camera/"summary.json"),erasure=digest(a.contours/"summary.json"),
        cohort="All previously bound level-camera near-rejected and selected nonempty historical landmarks. The source review was originally accepted for all. Apply STOP only if stated policy triggers; otherwise leave all historical actions unchanged. No source handoff or later control change. Treat a source with missing evidence as abstention for that rule.",
        definitions="Direct distance uses source seed-0 perceptual point with native 0.6m STOP radius, native output in controls or near-gate-only ablation in rejected cases. Observed Qwen uses the frozen seed-173 prompt, strict pixel signature also requires candidate erasure and sham. Privileged mask oracle uses IoU>=.5. Legal-pose oracle uses the official goal-view geodesic. Unconditional and no intervention are controls. All outputs remain retrospective one-decision interventions."))
    allrows=[]
    for i,c in enumerate(regs["cases"]):
        name=f"{i:03d}_{c['uid'].replace(':','_')}.json"
        o=json.loads((a.stop/name).read_text());rv=json.loads((a.camera/"rows"/name).read_text())
        if rv["selection"]!="test" or not o["original_registration"]:continue
        bound=json.loads((a.landmarks/name).read_text())
        fr=bound["frames"][str(bound["t"])];det,=fr["proposals"]
        mask=any(v["iou"]>=.5 for v in det["legal"])
        w=rv["measured"]["stay"]
        verdict=bool(w["accepted"]);actual=o["stops"]["source_stop"]
        erased=json.loads((a.contours/"rows"/name).read_text())
        field="without_near_gate" if rv["group"]=="empty" else "native"
        point=det["trials"][0][field]["goal"];xy=float(np.linalg.norm(point["camera_xyz"][:2]))
        close=xy<=.6
        correct_site=bool(actual["success"])
        decisions=dict(never=False,always=True,review_yes=verdict,pixel_specific=bool(erased["signature"]),
                       native_stop_radius=close,review_and_stop_radius=verdict and close,
                       oracle_mask=mask,oracle_mask_and_stop_radius=mask and close,
                       oracle_pose=correct_site,oracle_pose_and_review=correct_site and verdict,
                       oracle_pose_and_mask=correct_site and mask)
        allrows.append(dict(uid=c["uid"],scene=c["uid"].rsplit(":",1)[0],group=rv["group"],t=bound["t"],
            score=det["confidence"],range_xy=xy,stop=actual,original_success=o["archived"]["success"],
            original_spl=o["archived"]["spl"],sham_available=erased["judgments"].get("erase_sham") not in (None,"unavailable"),
            decisions=decisions))
    save(a.out/"rows.json",allrows)
    save(a.out/"summary.json",dict(registered=len(regs["cases"]),included=len(allrows),
         groups={g:aggregate(allrows,g) for g in ("empty","nonempty")}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("landmarks","stop","camera","contours","out"):p.add_argument(n,type=Path)
    run(p.parse_args())
