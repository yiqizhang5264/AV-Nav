"""Seal source-only forecasts for the fit-calibrated censoring prior on all new starts."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from scipy.ndimage import minimum_filter
from ray_relay import INVERSE_DEPTH
from ray_relay_observable import score
from ray_tail_calibration import distribution
from voxel_context_source import digest,put


def main(a):
    while not (a.pred/"seal.json").is_file():
        if not a.wait:raise ValueError("Main action seal not ready")
        time.sleep(20)
    s=json.loads((a.pred/"seal.json").read_text())
    root=a.base/"source";idx=root/"sources.jsonl"
    assert s["source_index_sha"]==digest(idx.read_bytes())
    w=json.loads(a.fit.read_text())["near_bin_mass"]
    cal,weights=distribution(w)
    public={r["row_sha256"]:r for r in map(json.loads,idx.open())}
    rows=[]
    a.out.mkdir(parents=True,exist_ok=False)
    for r in json.loads((a.pred/"source_geometry.json").read_text()):
        uid=r["row_sha256"];x=dict(uid=uid,status=r["status"],n=0)
        if r["status"]=="weak":
            pr=public[uid];z=np.load(root/uid/pr["source_arrays"])
            d=z["depth_norm"];mask=z["predicted_mask"];assert digest(d.tobytes())==pr["depth_norm_sha256"]
            inner=minimum_filter(mask.astype(np.uint8),size=11,mode="constant",cval=1)>0
            yy,xx=np.where(inner&(d==1));i=np.linspace(0,len(xx)-1,min(len(xx),1024),dtype=int)
            x["n"]=len(xx)
            if len(i):
                sx,sy=xx[i,None],yy[i,None];out={}
                for step in (.25,.5,1.):
                    key=str(step)
                    out[key+"_censored"]=score(sx,sy,INVERSE_DEPTH[None,:],step).mean(axis=1)
                    out[key+"_calibrated"]=score(sx,sy,cal[None,:],step)@weights
                    out[key+"_point"]=score(sx,sy,np.array([[5.]]),step).mean(axis=1)
                p=a.out/(uid+".npz");np.savez_compressed(p,xx=sx[:,0],yy=sy[:,0],**out)
                x["prediction_sha"]=digest(p.read_bytes())
        rows.append(x)
    put(a.out/"index.json",rows);put(a.out/"seal.json",dict(n=len(rows),weak=sum(r["status"]=="weak" for r in rows),
        exposed=sum(r["n"]>0 for r in rows),fit=digest(a.fit.read_bytes()),near_mass=w,
        source=s["source_index_sha"],main_action_sha=s["action_sha"],index_sha=digest((a.out/"index.json").read_bytes())))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("base","pred","fit","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--wait",action="store_true");main(p.parse_args())
