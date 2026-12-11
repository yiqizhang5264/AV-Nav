"""Compute paired population effects and accessible stopping opportunities from the registered historical census."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import time
import numpy as np
from source_pair import digest,save


def run(source,out):
    out.mkdir(parents=True,exist_ok=False)
    spec=json.loads((source/"design.json").read_text());rules=spec["rules"]
    save(out/"design.json",dict(source=digest(source/"design.json"),code=digest(Path(__file__)),
        scope="All originally assessed cases with independently reproduced original terminal. For an untriggered policy use its actual original final. The legal-location oracle is an upper bound for earlier STOP on trajectories the baseline already visited; it is not an online policy. Stronger conditional bounds use same-step accepted contour or native navigate mode. The two can overlap.",
        inference="Episode-weighted matched difference, 5,000 whole-scene bootstrap replicates; aggregate estimates conditional on passing terminal registration; number of unbound cases shown. Distinguish confidence for replayed observations from generalization across scenes."))
    while not (source/"summary.json").exists():time.sleep(8)
    records=[json.loads(p.read_text()) for p in sorted((source/"episodes").glob("*.json"))]
    raw=json.loads((source/"summary.json").read_text())
    if len(records)!=raw["registered"] or len({r["episode"] for r in records})!=len(records):raise ValueError("Wrong enrollment")
    bound=[r for r in records if r["bound"]];scenes=sorted({r["scene"] for r in bound})
    byscene=defaultdict(list)
    for r in bound:byscene[r["scene"]].append(r)
    draws=np.random.default_rng(264).integers(len(scenes),size=(5000,len(scenes)))
    effects={};events=Counter();sorts=defaultdict(Counter);relations=defaultdict(Counter)
    for r in bound:
        observed=r["arms"];base=str(int(r["original"]["success"]))
        flags={k:k in observed for k in rules}
        label="not_on_original_route"
        if flags["oracle_legal"]:
            if flags["oracle_legal_and_fresh_accept"] and flags["oracle_legal_at_first_or_later_navigate"]:label="both_fresh_review_and_navigate"
            elif flags["oracle_legal_and_fresh_accept"]:label="fresh_review_only"
            elif flags["oracle_legal_at_first_or_later_navigate"]:label="navigate_only"
            else:label="neither_fresh_review_nor_navigate"
        events[base+"/"+label]+=1
        for k in ("scene","category","policy_sha"):
            sorts[k+"/"+str(r[k])][base+"/"+label]+=1
        if flags["oracle_legal"] and flags["first_accepted_mask"]:
            dt=observed["first_accepted_mask"]["t"]-observed["oracle_legal"]["t"]
            relations[base]["accept_before_first_legal" if dt<0 else "accept_after_first_legal" if dt>0 else "same_step"]+=1
    for k in rules:
        rows=[]
        for scene in scenes:
            vals=[]
            for r in byscene[scene]:
                q=r["arms"].get(k);base=r["original"];m=q or base
                vals.append([m["success"]-base["success"],m["spl"]-base["spl"],r["n"]-1-q["t"] if q else 0.,1])
            rows.append(np.sum(vals,axis=0))
        mat=np.asarray(rows);s=mat.sum(axis=0);boot=mat[draws].sum(axis=1)
        effects[k]={f:dict(mean=float(s[i]/s[3]),cluster95=np.quantile(boot[:,i]/boot[:,3],[.025,.975]).tolist())
                    for i,f in enumerate(["delta_sr","delta_spl","saved_actions"])}
    save(out/"strata.json",dict(sorts))
    save(out/"summary.json",dict(n=len(records),bound=len(bound),unbound_uids=[r["episode"] for r in records if not r["bound"]],
         original_success=sum(int(r["original"]["success"]) for r in records),bound_original_success=sum(int(r["original"]["success"]) for r in bound),
         timing_order=relations,partitions_by_original_success=events,effects=effects,raw_counts=raw["counts"],
         valid_step_distances=sum(r["logged_available"] for r in bound),
         logged_eligibility_disagreements=sum(r["logged_legal_disagreements"] for r in bound),
         logged_metric_disagreements_gt_1cm=sum(r["logged_distance_disagreements_gt_1cm"] for r in bound),
         original_replay_table=digest(source/"summary.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("source",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.source,a.out)
