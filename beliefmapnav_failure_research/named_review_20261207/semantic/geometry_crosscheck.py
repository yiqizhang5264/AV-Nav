"""Independently resolve endpoint discrepancies caused by subsampling geodesic query history."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("observations",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    sys.path.insert(0,str(a.root/"checkout/beliefmapnav_failure_research/scripts"))
    import habitat_sim as hs
    import probe_action_geometry as geo
    from replay_full_opportunities import EngineCache,check_start,measure_motion,run_config
    from observe_named import load_lines
    src=list(map(json.loads,a.observations.read_text().splitlines()))
    idx={r["episode_uid"]:r for r in geo.read_csv(a.root/"data/episode_master_index.csv")}
    geom=load_lines(a.root/"diagnostics/full_opportunities_01/episodes.jsonl")
    timeline=load_lines(a.root/"diagnostics/module_events_02/timeline.jsonl.gz")
    engines=EngineCache(hs)
    records=[]
    try:
        for s in src:
            if s["geometry"]["aligned"]:
                continue
            uid=s["uid"]
            row=idx[uid]
            run,flat,block=run_config(Path(row["provenance_path"]).with_name("stderr.log"))
            ep,mesh,_,groups,sha=geo.episode_geometry(row,run)
            eng=engines.get(row,ep,mesh,run,flat,block["extracted_block_sha256"])
            check_start(eng,ep)
            acts=[x["action"] for x in timeline[uid]["rows"]]
            assert hashlib.sha256(bytes(acts)).hexdigest()==s["actions_sha256"] and sha==s["dataset_sha256"]
            poses,dist=measure_motion(hs,eng,acts,np.concatenate([g[2] for g in groups]))
            trace=geom[uid]["cached_distance_trace_m"]
            pose_by_anchor=[float(np.linalg.norm(poses[x["t"]]-x["pre_xyz"])) for x in s["selected"]]
            err=np.max(np.abs(np.asarray(trace)-np.asarray(dist)))
            end=s["geometry"]
            endpoint=max(abs(dist[-2]-end["logged_pre_m"]),abs(dist[-1]-end["logged_post_m"]))
            OK=bool(err<=1e-5 and endpoint<0.01 and max(pose_by_anchor)<=1e-5 and s["mapping"]["aligned"] and end["stairs_agree"])
            records.append(dict(uid=uid,reference_trace_max_error_m=float(err),native_endpoint_max_error_m=float(endpoint),
                    observed_vs_reference_pose_error_m=pose_by_anchor,all_anchor_geometry_verified=OK,
                    photo_registered_steps=[x["t"] for x in s["selected"] if x["aligned"]] if OK else []))
    finally:
        engines.close()
    with a.out.open("x") as f:
        json.dump(dict(results=records,inputs_sha256={str(a.observations):geo.checksum(a.observations),
                  str(Path(__file__)):geo.checksum(Path(__file__))}),f,indent=2)


if __name__=="__main__":
    main()
