"""Read-only geometric audit of logged poses. No RGB rendering, no policy overrides."""
import os, sys, time, json, gzip, hashlib, subprocess
from pathlib import Path
R=Path('/home/zyq/AV-Nav/runs')
def read(p):return json.loads(p.read_bytes())
def jl(p):return [json.loads(l)for l in p.read_bytes().splitlines()]
anal=R/'ch4_night_evidence_20270102a'
os.environ.update(CUDA_VISIBLE_DEVICES='',HABITAT_SIM_LOG='quiet',MAGNUM_LOG='quiet',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
h=Path('/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research/experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json')
sys.path[:]=[str(Path(__file__).resolve().parent),*filter(None,read(h)['paths'])]
import habitat_sim as hs
from scipy.spatial.transform import Rotation
import numpy as np
import yaml

def prepare(p):
    info=read(p/'identity.json')
    blob=Path(info['shard']).read_bytes()
    assert hashlib.sha256(blob).hexdigest()==info['shard_sha256']
    dataset=json.loads(gzip.decompress(blob))
    ep=dataset['episodes'][info['row_index']]
    assert ep['start_position']==info['start_position'] and ep['start_rotation']==info['start_rotation']
    ends=[x['agent_state']['position'] for g in dataset['goals_by_category'][info['scene']+'.basis.glb_'+info['category']] for x in g['view_points']]
    c=yaml.safe_load((p/'hydra/.hydra/config.yaml').read_text())['habitat']
    agent=c['simulator']['agents']['main_agent']
    assert agent['height']==.88 and agent['radius']==.18
    assert c['task']['measurements']['distance_to_goal']['distance_to']=='VIEW_POINTS'
    assert c['task']['measurements']['success']['success_distance']==.1
    assert c['simulator']['default_agent_navmesh'] and not c['simulator']['navmesh_include_static_objects']
    base=p/'workspace'/'data/scene_datasets'
    conf=hs.SimulatorConfiguration()
    conf.scene_dataset_config_file=str((p/'workspace'/ep['scene_dataset_config']).resolve())
    conf.scene_id=str((base/ep['scene_id']).resolve())
    conf.create_renderer=False
    conf.load_semantic_mesh=False
    conf.enable_physics=False
    if hasattr(conf,'requires_textures'):conf.requires_textures=False
    settings=hs.nav.NavMeshSettings()
    settings.set_defaults()
    settings.agent_radius=agent['radius']
    settings.agent_height=agent['height']
    settings.include_static_objects=False
    conf.navmesh_settings=settings
    ac=hs.agent.AgentConfiguration()
    ac.sensor_specifications=[]
    ac.height=agent['height'];ac.radius=agent['radius']
    sim=hs.Simulator(hs.Configuration(conf,[ac]))
    return sim,ep,ends

def check(v,standalone=True):
    p=Path(v['run'])
    sim,ep,ends=prepare(p)
    try:
        pf=sim.pathfinder
        assert pf.is_loaded
        radius=pf.nav_mesh_settings.agent_radius
        assert abs(radius-.18)<1e-6
        pr=jl(p/'prefix.jsonl')
        pts=np.asarray([z['gps']for z in pr])
        pos=Rotation.from_quat(ep['start_rotation']).apply(pts)+ep['start_position']
        req=hs.MultiGoalShortestPath()
        req.requested_ends=np.array(ends,dtype=np.float32)
        def distance(start):
            req.requested_start=np.asarray(start,np.float32)
            pf.find_path(req)
            return req.geodesic_distance
        dist=[distance(x) for x in pos]
        observed=float(v['distance'])
        md=abs(dist[-1]-observed)
        assert all(np.isfinite(dist))
        steps=[i for i,d in enumerate(dist) if d<.1]
        result=dict(uid=v['uid'],kind=v['kind'],run=v['run'],version=v['version'],expected=observed,navmesh_radius=radius,
              start=dist[0],dataset_start=ep['info']['geodesic_distance'],last=dist[-1],abs_error=md,matched=md<.001,
              min_geo=min(dist),argmin=int(np.argmin(dist)),success_steps=steps,distances=dist)
        print(v['uid'],v['kind'],len(pr),'start',dist[0],ep['info']['geodesic_distance'],'last',dist[-1],observed,'eligible',steps[:20],flush=True)
        return result
    finally:
        sim.close()

def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    out=Path(sys.argv[1]).resolve()
    assert out.parent==R and out.name.startswith('ch4_night_geo')
    out.mkdir()
    src=jl(anal/'classified.jsonl')
    ids={v['uid']for v in src if v['old_below'] and v['kind']=='main'}
    cases=[x for x in src if x['uid'] in ids and (x['kind']=='main' or x['version'][:7] in ('4c34bc2','a9129e8'))]
    assert len(ids)==5
    (out/'manifest.json').write_text(json.dumps(dict(script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),version=hs.__file__,
                      commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),cases=[x['run']for x in cases])))
    with (out/'paths.jsonl').open('x') as f:
        for v in cases:
            result=check(v)
            f.write(json.dumps(result,allow_nan=False)+'\n')
            f.flush()
            time.sleep(1)
    print('complete',len(cases))
if __name__=='__main__':main()
