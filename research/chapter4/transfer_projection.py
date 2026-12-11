"""Check the deployable geometry code and sensor-range conversion against registered source frames."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import camera_geometry as geom
import instance_decision_value as model_api
from source_pair import digest,save


def measure(source,verdicts,model,out):
    m=json.loads(model.read_text())["model"]
    rvs=json.loads(verdicts.read_text())
    reviews=rvs.get("verdicts",rvs)
    spec=json.loads((source/"protocol.json").read_text())
    predicted=json.loads((source/"surface_predictions_ad5379c.json").read_text())
    if predicted["manifest_sha256"]!=spec["manifest_sha256"]:raise ValueError("Registration mismatch")
    by_uid={r["uid"]:r for r in predicted["rows"]}
    counts=Counter()
    rows=[]
    for ep in spec["samples"]:
        uid=ep["row_sha256"]
        if not by_uid[uid]["triggered"]:continue
        base=source/f'{ep["scene"]}_{ep["row_index"]}'
        pre=json.loads((base/"before_branches.json").read_text())
        with np.load(base/"stay.npz") as data:
            raw=data["depth"];mask=data["predicted_mask"].astype(bool)
        start=time.monotonic()
        plans=geom.view_plans(raw,mask,True)
        scores=geom.projected_scores(raw,mask,plans)
        if plans!=by_uid[uid]["commands"] or scores!=pre["frozen_ranks"]["scores"]:
            raise ValueError("Recovered source geometry differs at "+uid)
        counts["frozen_exact"]+=1
        # Emulate the deployed input, including float32 normalization/clipping.
        d=np.clip((raw-.5)/4.5,0.,1.).astype("f4")
        metric=np.where((d>0)&(d<1),.5+4.5*d,np.nan)
        plans_online=geom.view_plans(metric,mask,True)
        scores_online=geom.projected_scores(metric,mask,plans_online)
        source_score=pre["prefix"][-1]["target_boxes"][0]["confidence"]
        sig=reviews[uid] if source_score>=.8 else "weak"
        decide=lambda ps,ss:model_api.decide(m,sig,{k:len(v) for k,v in ps.items()},ss)["selected"]
        a,b=decide(plans,scores),decide(plans_online,scores_online)
        counts["same_commands"]+=plans==plans_online
        counts["same_projection_integers"]+=scores==scores_online
        counts["same_selected_pose"]+=a==b and plans[a]==plans_online[b]
        rows.append(dict(uid=uid,raw_choice=a,deployed_choice=b,raw_commands=plans[a],
                         online_commands=plans_online[b],source_mask_pixels=int(mask.sum()),
                         valid_raw=int((mask&(raw>=.5)&(raw<=5)).sum()),
                         valid_deployed=int((mask&np.isfinite(metric)).sum()),
                         max_pixel_difference=max(abs(scores[k]-scores_online[k]) for k in scores),
                         cpu_pair_s=time.monotonic()-start))
    save(out,dict(registered=len(spec["samples"]),counts=dict(counts),source_sha=digest(source/"protocol.json"),
                  model_sha=digest(model),records=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("source","verdicts","model","out"):p.add_argument(n,type=Path)
    a=p.parse_args();measure(a.source,a.verdicts,a.model,a.out)
