"""Does the raw score rank regulated same-instance source cues? Conditions on the originating scan."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


def analyze(rows,scene_ids):
    bands={"low":lambda x:x<.4,"mid":lambda x:.4<=x<.8,"high":lambda x:x>=.8}
    out={k:dict(Counter(r["majority"] for r in rows if pred(r["score"]))) for k,pred in bands.items()}
    points=[(r["score"],r["majority"]=="legal_goal",r["scene"]) for r in rows if r["majority"] in ("legal_goal","other_informative_raw")]
    # Pair-level U statistic with midranks, aggregated by full physical-scene multiplicities.
    pos=[t for t in points if t[1]]; neg=[t for t in points if not t[1]]
    keys={s:i for i,s in enumerate(scene_ids)}
    total=np.zeros((len(scene_ids),len(scene_ids)));wins=total.copy()
    for p in pos:
        for n in neg:
            i,j=keys[p[2]],keys[n[2]]
            total[i,j]+=1;wins[i,j]+=float(p[0]>n[0])+.5*float(p[0]==n[0])
    pgrid=np.random.default_rng(20261213).multinomial(len(scene_ids),np.full(len(scene_ids),1/len(scene_ids)),size=3000)
    numer=(pgrid@wins*pgrid).sum(axis=1);denom=(pgrid@total*pgrid).sum(axis=1)
    vals=numer[denom>0]/denom[denom>0]
    threshold={}
    for cutoff in [.4,.6,.8]:
        high=[r for r in rows if r["score"]>=cutoff]
        threshold[str(cutoff)]=dict(proposals=len(high),counts=Counter(r["majority"] for r in high),all_legally_dominated=sum(r["majority"]=="legal_goal" for r in rows),
            legal_recall_inside_triggered_cues=sum(p[0]>=cutoff for p in pos)/len(pos) if pos else None)
    return dict(episodes_with_cue=len(rows),scene_clusters=len(scene_ids),scored_after_resolving=[len(pos),len(neg)],bands=out,thresholds=threshold,
        auc=float(wins.sum()/total.sum()) if total.sum() else None,scene_bootstrap_ci=np.quantile(vals,[.025,.975]).tolist() if len(vals) else None,valid_bootstraps=len(vals),
        caveat="AUC distinguishes a strict majority in an official legal instance from a majority in an informatively named nonlegal instance. Conditions on a model-delivered target cue and resolvable majority. No global detector FPR. Unknown or mixed masks are retained separately in threshold tables.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("resolved",type=Path);p.add_argument("protocol",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    orig=json.loads(a.resolved.read_bytes());meta=json.loads(a.protocol.read_bytes());scenes=sorted({r["scene"] for r in meta["samples"]})
    data=analyze(orig["rows"],scenes)
    with a.out.open("x") as f:json.dump(data,f,indent=2,allow_nan=False)
