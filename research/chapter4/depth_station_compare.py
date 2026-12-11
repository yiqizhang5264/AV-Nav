"""Compare native cold and converged CPU range-map direction readouts by identity."""
import argparse
from collections import Counter
import json
from pathlib import Path


def main(a):
    cases=json.loads(a.cases.read_text());rows=[];counts={}
    for fold,selected in cases.items():
        stat=Counter()
        for case in selected:
            record=[json.loads((p/(case["row_sha256"]+".json")).read_text()) for p in [a.cold,a.stable]]
            assert all(r["row_sha256"]==case["row_sha256"] and r["fold"]==fold for r in record)
            for i,name in enumerate(["stay","left"]):
                res=[]
                for r in record:
                    q=r["frames"][i]["station"]
                    dir_={s:[q["best"][s][arm]["yaw"] for arm in ["native","float"]] for s in ["nearest","farthest"]}
                    tie=[q["best"]["nearest"][arm]["ties"] for arm in ["native","float"]]
                    res.append(dict(yaw=dir_["nearest"],same_duplicate_resolution=dir_["nearest"]==dir_["farthest"],
                        ties=tie,flipped=(dir_["nearest"][0]!=dir_["nearest"][1]),
                        duplicate_pixels=sum(s["duplicate_count"] for s in q["choices"]),
                        depth_changed=sum(s.get("cold_vs_stable_depth_pixels",0) for s in q["choices"])))
                cold,stable=res;stat["states"]+=1
                stat["cold_direction_flips"]+=cold["flipped"]
                stat["stable_direction_flips"]+=stable["flipped"]
                stat["same_flip_both_modes"]+=cold["flipped"] and stable["flipped"] and cold["yaw"]==stable["yaw"]
                stat["cold_or_stable_tied"]+=max(cold["ties"]+stable["ties"])>1
                stat["orientation_pair_changed_with_render_mode"]+=cold["yaw"]!=stable["yaw"]
                stat["duplicate_pixels"]+=cold["duplicate_pixels"]+stable["duplicate_pixels"]
                rows.append(dict(fold=fold,category=case["category"],uid=case["row_sha256"],frame=name,cold=cold,stable=stable))
        counts[fold]=stat
    with a.out.open("x") as f:json.dump(dict(counts=counts,rows=rows),f,indent=2)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ["cases","cold","stable","out"]:p.add_argument("--"+name,type=Path,required=True)
    main(p.parse_args())
