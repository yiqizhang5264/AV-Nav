"""Decompose same-target image, range, and detector-threshold outcomes at sealed actions."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import beta

from ray_relay_evaluate import ARMS
from voxel_context_source import digest, put


def endpoints(r, arm):
    if r["status"]!="weak":
        return {}
    m=r["arms"][arm]
    matched=bool(r["source_group"]=="legal" and m["reached"] and m["same_source_iou"]>=.5)
    strong=matched and m["top_confidence"]>=.8
    return dict(reidentified=matched,strong_reidentified=strong,reliable=m["direct_same"],
        strong_reliable=m["strong_direct_same"],reidentified_without_reliable=matched and not m["direct_same"],
        moderate_surface=matched and m["legal_measurable"]>=max(100,int(np.ceil(m["eroded_pixels"]*.25))),
        strict_surface=matched and m["legal_measurable"]>=max(100,int(np.ceil(m["eroded_pixels"]*.75))),
        false_strong_measured=m["false_strong_measured"],cost=m["actions"],travel=m["travel_m"],
        reached=m["reached"])


def comparison(rows, arm, ref, key):
    scenes=sorted({r["scene"] for r in rows})
    if not scenes:
        return None
    totals=[]
    for scene in scenes:
        group=[r for r in rows if r["scene"]==scene]
        diffs=np.array([int(endpoints(r,arm).get(key,False))-int(endpoints(r,ref).get(key,False)) for r in group])
        totals.append([int((diffs>0).sum()),int((diffs<0).sum()),len(group)])
    stats=np.array(totals)
    wins, losses, n=stats.sum(axis=0)
    rng=np.random.default_rng(581200)
    drawn=stats[rng.integers(0,len(scenes),size=(5000,len(scenes)))].sum(axis=1)
    change=(drawn[:,0]-drawn[:,1])/drawn[:,2]
    discordant=int(((stats[:,0]+stats[:,1])>0).sum())
    # This bounds an event in a scene-size sample. It is not an episode effect interval.
    upper=float(beta.ppf(.95,discordant+1,len(scenes)-discordant)) if discordant<len(scenes) else 1.
    return dict(wins=int(wins),losses=int(losses),registered=int(n),scenes=len(scenes),
       difference=float((wins-losses)/n),cluster_interval=np.percentile(change,[2.5,97.5]).tolist(),
       discordant_scenes=discordant,one_sided_95_scene_discordance_upper=upper)


def main(args):
    while not all((args.nav/name).is_file() for name in ("summary.json","rows.json")):
        if not args.wait:raise ValueError("Completed primary evaluation required")
        time.sleep(20)
    summary=json.loads((args.nav/"summary.json").read_text())
    rows=json.loads((args.nav/"rows.json").read_text())
    if len(rows)!=summary["n"] or len({r["uid"] for r in rows})!=summary["n"]:
        raise ValueError("Wrong registered denominator")
    by_policy={}
    pairs={}
    for scope,group in (("all",rows),("weak",[r for r in rows if r["status"]=="weak"]),
                        ("legal",[r for r in rows if r.get("source_group")=="legal"])):
        by_policy[scope]={}
        pairs[scope]={}
        for arm in ARMS:
            counts=Counter()
            for r in group:
                counts.update(endpoints(r,arm))
            by_policy[scope][arm]=dict(counts,n=len(group))
        for ref in ARMS:
            if ref!="relay_censored":
                pairs[scope][ref]={k:comparison(group,"relay_censored",ref,k)
                    for k in ("reidentified","strong_reidentified","reliable","strong_reliable","false_strong_measured")}
    args.out.mkdir(exist_ok=False,parents=True)
    put(args.out/"summary.json",dict(n=len(rows),ordinary_nav_inputs=digest((args.nav/"rows.json").read_bytes()),
        choices_sha=summary["shared_choices"],endpoint_sha=summary["observed_endpoints"],groups=by_policy,
        comparisons=pairs,units="Favorable/lost are endpoint transitions under a branch, not navigation success."))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--nav",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--wait",action="store_true")
    main(p.parse_args())
