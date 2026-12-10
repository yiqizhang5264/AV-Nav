"""Audit membership of perception-selected XY surface points using registered labels after selection."""
import argparse
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    base=parser.parse_args().run
    import cv2
    import numpy as np
    from depth_camera_filtering import filter_depth
    data=json.loads((base/"perception/results.json").read_text())
    cfg=data["depth"]
    out=[]
    for view in data["results"]:
        name=view["name"]
        for box in view["admissions"]:
            if name=="history_262":
                points=[r["goal_xy"] for r in json.loads((base/"gate_only.json").read_text())["trials"]]
            else:
                points=[t["conditional_goal_camera_xy"] if t["policy_admissible_if_vqa_yes"] else None for t in box["trials"]]
            if not any(p is not None for p in points):
                continue
            with np.load(base/"views"/(name+".npz")) as f:
                raw=f["depth"].squeeze()
                labels=f["labels"]
            mask=cv2.imread(str(base/"perception"/box["mask"]),cv2.IMREAD_GRAYSCALE)
            m=cv2.erode(mask,None,iterations=cfg["erosion"])>0
            low,high=cfg["min_depth"],cfg["max_depth"]
            d=filter_depth((raw.clip(low,high)-low)/(high-low),blur_type=None)
            d[d==0]=1
            d=d*(high-low)+low
            trials=[]
            for seed,point in enumerate(points):
                if point is None:
                    continue
                forward,left=point
                u=int(round(cfg["width"]//2-left*cfg["focal"]/forward))
                col=np.flatnonzero(m[:,u] & np.isclose(d[:,u],forward,rtol=0,atol=2e-6))
                assert col.size, (name,point,u)
                ids=[int(x) for x in np.unique(labels[col,u])]
                trials.append(dict(seed=seed,u=u,possible_rows=col.tolist(),possible_legal_ids=ids))
            out.append(dict(view=name, box=box["index"], original_return_suppressed=(name=="history_262"), trials=trials))
    with (base/"point_identity.json").open("x") as f:
        json.dump(out,f,indent=2)
    print([(r["view"], [t["possible_legal_ids"] for t in r["trials"]]) for r in out])


if __name__=="__main__":
    main()
