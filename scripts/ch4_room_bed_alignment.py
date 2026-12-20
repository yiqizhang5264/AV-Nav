"""Retrospective audit of successful bed approaches that overlap living-room colours."""
import argparse
import csv
import gzip
import sys
import subprocess
import json
from pathlib import Path
from ch4_terminal_sensitivity import read, save

def inspect(a,v,archive):
    uid=v['uid']
    t=v['t']
    import cv2
    import habitat_sim as hs
    import numpy as np
    import quaternion
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from restore_native_sensor_snapshot import apply
    from replay_full_opportunities import check_start,run_config
    cv2.setNumThreads(1)
    row=next(r for r in geo.read_csv(a.root/'data/episode_master_index.csv') if r['episode_uid']==uid)
    run,flat,_=run_config(Path(row['provenance_path']).with_name('stderr.log'))
    ep,mesh,key,groups,ds=geo.episode_geometry(row,run)
    assert ds==geo.checksum(Path(row['dataset_file']))
    cfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
    specs,cam,tilt=sem.camera_and_actions(hs,flat)
    depth=hs.CameraSensorSpec()
    depth.uuid,depth.sensor_type,depth.sensor_subtype='depth',hs.SensorType.DEPTH,hs.SensorSubType.PINHOLE
    depth.resolution,depth.position,depth.orientation,depth.hfov=[cam['height'],cam['width']],cam['position'],cam['orientation'],cam['hfov']
    cfg.agents[0].sensor_specifications=specs+[depth]
    cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
    cfg.sim_cfg.gpu_device_id=0
    trace=archive[uid]
    sim=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
    ag=sim.get_agent(0)
    try:
        legal=[g for g in geo.load_dataset(Path(row['dataset_file']))[0]['goals_by_category'][key] if g['view_points']]
        table=sem.semantic_table(mesh.with_name(mesh.name.replace('.basis.navmesh','.semantic.txt')))
        mapping=sem.goal_mapping(sim.semantic_scene,table,legal,row['target_category'])
        assert mapping['aligned']
        ids=[g['semantic_id'] for g in mapping['goals']]
        assert max(check_start(sim,ep))<1e-5
        for cmd in trace[:t]:apply(ag,cmd,tilt)
        s=sim.get_sensor_observations()
        rgb=s['rgb'][:,:,:3].copy()
        photo=sem.compare_window(cv2,[t],{t:sem.archived_panel(cv2,Path(v['image']),cam)},{t:rgb})[t]
        pose=ag.get_state().sensor_states['rgb']
        fx=cam['width']/2/np.tan(np.deg2rad(cam['hfov']/2))
        y,x=np.where(np.isin(s['semantic'].reshape(480,640),ids))
        d=s['depth'].reshape(480,640)[y,x]
        good=(d>0)&np.isfinite(d)
        delta=np.column_stack(((x+.5-320)/fx,(240-y-.5)/fx,-np.ones(len(x))))*d[:,None]
        surface=delta[good]@quaternion.as_rotation_matrix(pose.rotation).T+np.asarray(pose.position)
        _,qy,_,qw=ep['start_rotation']
        yaw=2*np.arctan2(qy,qw)
        r=(surface-np.array(ep['start_position']))[:,[0,2]]
        pts=r@np.array([[-np.sin(yaw),-np.cos(yaw)],[-np.cos(yaw),np.sin(yaw)]])
        dsxy=np.linalg.norm(pts-v['aim'],axis=1)
        result=dict(uid=uid,t=t,dataset=ds,photo=photo,target_px=len(x),
                  target_box=[int(x.min()),int(y.min()),int(x.max()),int(y.max())] if len(x)else [],
                  closest_xy_m=float(dsxy.min()) if len(dsxy)else None,within_10cm=int((dsxy<.1).sum()))
        save(a.dst/(uid.replace(':','_')+'.json'),result)
        print(uid,t,photo['absolute_match_passed'],len(x),result['closest_xy_m'],result['within_10cm'],flush=True)
    finally:
        sim.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['root','src','dst']:p.add_argument(k,type=Path)
    a=p.parse_args()
    a.dst.mkdir(parents=True)
    rt=read(a.root/'experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json')
    sys.path[:]=[str(a.root/'checkout/beliefmapnav_failure_research/scripts'),*filter(None,rt['paths'])]
    cases={v['uid']:v for v in read(a.src/'cohort.json')['cases'] if v.get('readout') and
          v['success'] and v['readout']['aim']['20']['majority']=='living'}
    save(a.dst/'meta.json',dict(argv=sys.argv,cases=list(cases),
        revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
    with gzip.open(a.root/'diagnostics/module_events_02/timeline.jsonl.gz')as f:
        archive={r['episode_uid']:[x['action'] for x in r['rows']] for r in map(json.loads,f) if r['episode_uid'] in cases}
    for v in cases.values():inspect(a,v,archive)

