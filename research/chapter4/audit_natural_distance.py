"""Resolve disagreements with the historical per-step geodesic without dropping original observations."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import sys
import time

import numpy as np
from source_pair import HIST,ROOT,digest,save


def run(a):
    a.out.mkdir(exist_ok=True,parents=True)
    design=json.loads((a.source/"plan.json").read_text())
    sys.path[:0]=[str(ROOT/"checkout/beliefmapnav_failure_research/scripts"),*filter(None,json.loads(HIST.read_text())["paths"])]
    import habitat_sim as hs
    import probe_action_geometry as geo,probe_habitat_motion as motion
    from replay_full_opportunities import check_start
    with (ROOT/"data/episode_master_index.csv").open(encoding="utf-8-sig",newline="") as f:
        master={q["episode_uid"]:q for q in csv.DictReader(f)}
    uids=set(design["ids"])
    with gzip.open(ROOT/"diagnostics/module_events_02/timeline.jsonl.gz","rt") as f:
        seqs={q["episode_uid"]:q["rows"] for q in map(json.loads,f) if q["episode_uid"] in uids}
    if not (a.out/"protocol.json").exists():save(a.out/"protocol.json",dict(plan=digest(a.source/"plan.json"),code=digest(Path(__file__)),
        method="For every per-step source-distance rejection, reconstruct all body positions without rendering; independently compare cached all-steps, late-queried all-goal, per-instance minima, native metrics, and original geodesic row order. No change to primary bound denominator."))
    bad=[]
    for i,uid in enumerate(design["ids"]):
        name=f"{i:03d}_{uid.replace(':','_')}.json"
        p=a.source/name
        while not p.exists():time.sleep(4)
        r=json.loads(p.read_text())
        if r["status"]!="unbound_source_geodesic":continue
        if (a.out/name).exists():bad.append(name);continue
        row=master[uid];t=r["source_t"];seq=seqs[uid]
        log=Path(row["provenance_path"]).with_name("stderr.log")
        settings=geo.settings(log)
        ep,mesh,_,groups,_=geo.episode_geometry(row,settings)
        flat,_=geo.extract_config(log)
        cfg,_=motion.create_config(hs,row,ep,mesh,settings,flat)
        engine=hs.Simulator(cfg)
        try:
            if max(check_start(engine,ep))>=1e-5:raise ValueError("Start mismatch")
            agent=engine.get_agent(0)
            positions=[]
            for step in seq:
                positions.append(agent.get_state().position.copy())
                if step["action"] in (1,2,3):agent.act(step["action"])
            terminal=agent.get_state().position.copy()
            ends=np.concatenate([g[2] for g in groups])
            q1=geo.distance_query(hs,engine.pathfinder,ends)
            all_steps=[q1(pos) for pos in positions]
            q2=geo.distance_query(hs,engine.pathfinder,ends)
            last_sparse=q2(positions[-1]);final_sparse=q2(terminal)
            source_late=q2(positions[t])
            each=[geo.distance_query(hs,engine.pathfinder,g[2])(positions[t]) for g in groups]
            reported=seq[t]["distance_m"]
            pairs=[(j,d,s["distance_m"]) for j,(d,s) in enumerate(zip(all_steps,seq)) if d is not None and s["distance_m"] is not None]
            mismatches=[dict(t=j,replay=d,logged=v) for j,d,v in pairs if abs(d-v)>.01]
            record=dict(uid=uid,source_sha=digest(p),t=t,xyz=positions[t].tolist(),logged=reported,
                fresh_all_ends=geo.distance_query(hs,engine.pathfinder,ends)(positions[t]),all_steps=all_steps[t],terminal_then_source=source_late,
                per_instance=each,per_instance_min=min(x for x in each if x is not None),sparse_end=[last_sparse,final_sparse],
                real_end=r["terminal"],window=[dict(t=j,action=seq[j]["action"],logged=seq[j]["distance_m"],reproduced=all_steps[j])
                    for j in range(max(0,t-3),min(len(seq),t+4))],mismatch_count=len(mismatches),comparable=len(pairs),
                max_abs=max((abs(d-v) for _,d,v in pairs),default=None),mismatch_examples=mismatches[:20])
        finally:engine.close()
        save(a.out/name,record);bad.append(name)
        print(uid,reported,all_steps[t],source_late,flush=True)
    save(a.out/"summary.json",dict(registered=len(uids),investigated=bad))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("source","out"):p.add_argument(n,type=Path)
    run(p.parse_args())
