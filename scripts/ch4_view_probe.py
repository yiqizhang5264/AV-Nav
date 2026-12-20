"""Restore archived inputs. Audit metric depth before sensor clipping or scan fixed-route endpoints."""
import argparse
import sys
import subprocess
import json
from pathlib import Path
from ch4_terminal_sensitivity import read, save, sensor_hash


def main():
    p=argparse.ArgumentParser()
    for name in ['root','run','dst']:p.add_argument(name,type=Path)
    choice=p.add_mutually_exclusive_group(required=True)
    choice.add_argument('--branches',type=Path)
    choice.add_argument('--depth-at',type=int)
    a=p.parse_args()
    a.dst.mkdir(parents=True)
    paths=read(a.root/'experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json')['paths']
    sys.path[:]=[str(a.root/'checkout/beliefmapnav_failure_research/scripts'),*filter(None,paths)]
    import habitat_sim as hs
    import numpy as np
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from restore_native_sensor_snapshot import apply
    from replay_full_opportunities import check_start,run_config
    uid=read(a.run/'outcome.json')['identity']
    row=next(r for r in geo.read_csv(a.root/'data/episode_master_index.csv') if r['episode_uid']==uid)
    run,flat,_=run_config(Path(row['provenance_path']).with_name('stderr.log'))
    ep,mesh,key,groups,ds=geo.episode_geometry(row,run)
    assert ds==read(a.run/'identity.json')['shard_sha256']
    cfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
    specs,cam,tilt=sem.camera_and_actions(hs,flat)
    depth=hs.CameraSensorSpec()
    depth.uuid,depth.sensor_type,depth.sensor_subtype='depth',hs.SensorType.DEPTH,hs.SensorSubType.PINHOLE
    depth.resolution,depth.position,depth.orientation,depth.hfov=[cam['height'],cam['width']],cam['position'],cam['orientation'],cam['hfov']
    cfg.agents[0].sensor_specifications=specs+[depth]
    cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
    cfg.sim_cfg.gpu_device_id=0
    trace=list(map(json.loads,open(a.run/'prefix.jsonl')))
    sim=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
    ag=sim.get_agent(0)
    try:
        legal=[g for g in geo.load_dataset(Path(row['dataset_file']))[0]['goals_by_category'][key] if g['view_points']]
        table=sem.semantic_table(mesh.with_name(mesh.name.replace('.basis.navmesh','.semantic.txt')))
        mapping=sem.goal_mapping(sim.semantic_scene,table,legal,row['target_category'])
        assert mapping['aligned']
        ids=[g['semantic_id'] for g in mapping['goals']]
        save(a.dst/'meta.json',dict(argv=sys.argv,uid=uid,ids=ids,ds=ds,
             revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
        def start(t):
            assert max(check_start(sim,ep))<1e-5
            for f in trace[:t]:apply(ag,f['action'],tilt)
            ss=sim.get_sensor_observations()
            assert sensor_hash(ss['rgb'][:,:,:3].copy())==trace[t]['pre']['rgb']
            return ss
        if a.depth_at is not None:
            t=a.depth_at
            ss=start(t)
            dep=ss['depth'].reshape(480,640)
            norm=np.clip((dep-.5)/4.5,0,1).astype(np.float32)
            assert sensor_hash(norm[:,:,None])==trace[t]['pre']['depth']
            labels=ss['semantic'].reshape(dep.shape)
            def box(y,x):return [int(x.min()),int(y.min()),int(x.max()),int(y.max())] if len(x) else []
            sides=[]
            for ix in (0,608):
                y,x=np.where(norm[:,ix:ix+32]<=0)
                x=x+ix
                raw=dep[y,x]
                sid,counts=np.unique(labels[y,x],return_counts=True)
                sides.append(dict(n=len(y),box=box(y,x),zero=int((raw==0).sum()),
                      range_m=[float(raw.min()),float(raw.max())] if len(raw) else [],
                      labels=[[int(k),table.get(int(k),{}).get("category"),int(n)]for k,n in zip(sid,counts)]))
            result=dict(sides=sides,target_box=box(*np.where(np.isin(labels,ids))),t=t)
            save(a.dst/'sides.json',result)
            print(result)
        else:
            t=read(a.branches/'probe.json')['t']
            for path in sorted(a.branches.glob('branch_*.json')):
                b=read(path)
                start(t)
                for r in b['rows']:
                    if r.get('action'):apply(ag,r['action'],tilt)
                assert np.linalg.norm(ag.get_state().position-b['rows'][-1]['xyz'])<1.e-4
                probes=[]
                for yaw in range(12):
                    for offset in (None,4,5):
                        if offset:apply(ag,offset,tilt)
                        lab=sim.get_sensor_observations()['semantic']
                        probes.append(dict(yaw_steps_left=yaw,tilt=offset,pixels={n:int((lab==n).sum()) for n in ids}))
                        if offset:apply(ag,9-offset,tilt)
                    apply(ag,2,tilt)
                best=max(probes,key=lambda r:sum(r['pixels'].values()))
                save(a.dst/path.name,dict(source=str(path),probes=probes,peak=best))
                print(path.name,best)
    finally:sim.close()


if __name__=='__main__':main()

