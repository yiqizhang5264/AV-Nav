"""Measure original motion toward each frozen alternative around its previous selection."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

import habitat_sim as hs
import numpy as np


def main(root, routes, output):
    sys.path.insert(0,str(root/"scripts"))
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    from replay_full_opportunities import run_config

    index={r["episode_uid"]:r for r in geo.read_csv(root/"data/episode_master_index.csv")}
    with gzip.open(root/"diagnostics/module_events_02/timeline.jsonl.gz","rt") as f:
        events={r["episode_uid"]:r["rows"] for r in map(json.loads,f) if r["episode_uid"] in
                ("p53SfW6mjZe:50","p53SfW6mjZe:91")}
    result={}
    for eid,enter,leave,gate in [(50,226,248,386),(91,104,105,317)]:
        uid=f"p53SfW6mjZe:{eid}"
        row=index[uid]
        run,flat,cf=run_config(Path(row["provenance_path"]).with_name("stderr.log"))
        ep,mesh,key,groups,dsha=geo.episode_geometry(row,run)
        actions=geo.read_actions(row)
        r=json.loads((routes/f"p53SfW6mjZe_{eid}.json").read_text())
        cfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
        aim=np.asarray([r["arms"]["alternative"]["snapped_xyz"]],np.float32)
        with hs.Simulator(cfg) as eng:
            poses=motion.run_motion(eng,ep,actions)
            query=geo.distance_query(hs,eng.pathfinder,aim)
            dist=np.asarray([query(pos) for pos in poses])
            if abs(dist[gate]-r["arms"]["alternative"]["route_length_m"])>.01:
                raise ValueError("Frontier frame/coordinate discrepancy at gate")
            displacements=np.linalg.norm(np.diff(poses,axis=0),axis=1)
            ranges=[]
            for a,b in [(enter,leave),(leave,gate),(gate,500)]:
                act=np.asarray(actions[a:b])
                last=np.arange(max(a,b-5),b)
                ranges.append(dict(begin=a,stop_exclusive=b,approach_m=float(dist[a]-dist[b]),
                    start_geodesic_to_frozen_frontier_m=float(dist[a]),end_geodesic_m=float(dist[b]),
                    minimum_m=float(min(dist[a:b+1])),most_advanced_step=a+int(np.argmin(dist[a:b+1])),
                    actual_travel_m=float(sum(displacements[a:b])),actions=Counter(map(int,act)),
                    ineffective_forward=int(np.sum((act==1)&(displacements[a:b]<.05))),
                    last5_action_steps=last.tolist(),last5_approach_m=float(dist[last[0]]-dist[b]),
                    stdout_line_first=events[uid][a]["action_line"],stdout_line_last=events[uid][b-1]["action_line"]))
            result[uid]=dict(anchor=gate,source_frame_sha=r["source_sha256"],dataset_sha=dsha,intervals=ranges,
                changes=[dict(t=i,historical_action=int(actions[i]),frontier_distance_m=float(dist[i]),
                        stdout_action_line=events[uid][i]["action_line"])
                    for i in range(max(0,enter-1),leave+3)])
    with output.open("x") as f:
        json.dump(result,f,indent=2)
    for uid,r in result.items():
        for item in r["intervals"]:
            print(uid,*[item[k] for k in ["begin","stop_exclusive","approach_m","actual_travel_m","ineffective_forward"]])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ["root","routes","output"]:
        p.add_argument(k,type=Path)
    a=p.parse_args()
    main(a.root.resolve(),a.routes.resolve(),a.output)
