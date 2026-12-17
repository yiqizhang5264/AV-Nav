"""Re-score measured trajectories after the test. No control feedback or episode STOP."""
import json,sys,hashlib
from pathlib import Path
root,folder,out=map(Path,sys.argv[1:4])
hist=root/"experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json"
sys.path[:]=[str(root/"checkout/beliefmapnav_failure_research/scripts"),*filter(None,json.loads(hist.read_text())["paths"])]
import habitat_sim as hs
import numpy as np
import probe_action_geometry as geo
import probe_habitat_motion as motion
from runtime_summary import extract_config

idx=next(x for x in geo.read_csv(root/"data/episode_master_index.csv") if x["episode_uid"]=="p53SfW6mjZe:42")
k=Path(idx['provenance_path']).with_name("stderr.log")
run,flat=geo.settings(k),extract_config(k)[0]
ep,mesh,_,groups,dsha=geo.episode_geometry(idx,run)
cfg,_=motion.create_config(hs,idx,ep,mesh,run,flat)
prefix=geo.read_actions(idx)[:262]
sim=hs.Simulator(cfg)
result={}
try:
    agent=sim.get_agent(0)
    limit=flat['habitat.task.measurements.success.success_distance']
    for arm in sys.argv[4:]:
        base=folder/arm
        r=json.loads((base/'result.json').read_text())
        assert dsha==r['dataset_sha256']
        trace=json.loads((base/'trace.json').read_text())
        assert len(trace)==r['suffix'] and all(e['action'] in (1,2,3,4,5) for e in trace)
        events={t["frame_t"]:t["frame"]["name"] for t in r["trials"] if 'frame_t' in t}
        dist=geo.distance_query(hs,sim.pathfinder,np.concatenate([g[2] for g in groups]))
        motion.run_motion(sim,ep,prefix)
        anchor=agent.get_state().position.copy()
        scores=[]
        for i in range(len(trace)+1):
            pos=agent.get_state().position.copy()
            if i:
                assert abs(np.linalg.norm(pos-anchor)-np.linalg.norm(trace[i-1]["position"]))<1e-4
            distance=float(dist(pos))
            scores.append(dict(t=262+i,frame=events.get(262+i),world=pos.tolist(),
                               distance_m=distance,within=bool(distance<limit)))
            if i<len(trace) and trace[i]['action']<=3:
                agent.act(trace[i]['action'])
        result[arm]=dict(suffix_sha256=geo.checksum(base/'trace.json'),scores=scores)
        print(arm,[(s['t'],s['frame'],round(s['distance_m'],6)) for s in scores if s['frame'] or s in (scores[0],scores[-1])])
finally:
    sim.close()
with out.open('x') as f:
    json.dump(dict(metric='postflight distance to any valid category viewpoint, no stop issued',
                   threshold=limit,dataset_sha256=dsha,source=geo.checksum(Path(__file__)),results=result),f,indent=2)
