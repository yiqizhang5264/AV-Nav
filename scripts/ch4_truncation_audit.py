"""Post-hoc field-of-view test and rotation probes on frozen prefixes. Never an online sensor."""
import argparse,csv,gzip,hashlib,json,os,subprocess,sys
from pathlib import Path


def read(p):
    return json.loads(p.read_bytes())


def write(p,d):
    with p.open('x') as f:
        json.dump(d,f,allow_nan=False,indent=1,default=lambda v:v.tolist())


def main():
    p=argparse.ArgumentParser()
    for k in ('root','previous','run','out'):
        p.add_argument(k,type=Path)
    p.add_argument('--limit-ids',nargs='+',type=int)
    p.add_argument('--sweep',action='store_true',
                   help='Offline stress test at 12 headings and 5 pitches. No translations or policy input.')
    a=p.parse_args()
    src=a.root/'checkout/beliefmapnav_failure_research/scripts'
    hist=a.root/'experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json'
    helper=Path(__file__).resolve().parent
    sys.path[:]=[str(helper),str(src),*filter(None,read(hist)['paths'])]
    import cv2,numpy as np,habitat_sim as hs
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from replay_full_opportunities import check_start,run_config
    from restore_native_sensor_snapshot import apply
    from ch4_edge_signals import online,linked_labels,pose_quality,dimensions
    from functools import lru_cache
    run_config=lru_cache(maxsize=128)(run_config)
    cv2.setNumThreads(1)
    a.out.mkdir(exist_ok=False)
    index={r['episode_uid']:r for r in geo.read_csv(a.root/'data/episode_master_index.csv')}
    with (a.previous/'outcomes01/first92.csv').open(encoding='utf-8-sig') as fp:
        first=list(csv.DictReader(fp))
    assert len({r['uid'] for r in first})==len(first)==92
    ids={r['uid'] for r in first}
    with gzip.open(a.root/'diagnostics/module_events_02/timeline.jsonl.gz','rt') as fp:
        commands={d['episode_uid']:[k['action'] for k in d['rows']] for d in map(json.loads,fp)
                  if d['episode_uid'] in ids}
    H,W,F=dimensions()
    write(a.out/'audit.json',dict(command=sys.argv,commit=subprocess.check_output(
          ['git','rev-parse','HEAD'],text=True).strip(),version=hs.__version__,gpu=os.getenv('CUDA_VISIBLE_DEVICES'),
          files={str(i):geo.checksum(i) for i in [Path(__file__),helper/'ch4_edge_signals.py',src/'probe_semantic_windows.py',
          src/'restore_native_sensor_snapshot.py',a.previous/'outcomes01/first92.csv']},
          native=[480,640,79],wide=[H,W,F],history=12,crossing_px=3,offline=True))
    eng=None
    cache=None
    result=[]
    try:
        for r in sorted(first,key=lambda x:x['uid']):
            i,u=r['index'],r['uid']
            if a.limit_ids and int(i) not in a.limit_ids:continue
            old=a.previous/r['source']
            native=a.previous/'native11'/('scan%d'%(int(i)%2))/i
            late=a.run/'backfill'/i
            test=read(old/'scan.json')
            assert test['uid']==u and test['action_hash']==r['actions_sha']
            sources={}
            if r['fork']:
                sources['original']=old
                if 'boundary' in r['reason']:
                    sources['boundary']=old
                else:
                    b=read(late/'scan.json')
                    assert b['uid']==u and b['dataset_hash']==r['dataset_sha'] and b['action_hash']==r['actions_sha']
                    assert b['config']==test['config'] and b['baseline_actions']==test['baseline_actions']
                    # Causal prefix should recover the old detector event even when skipping it.
                    seen=[v for v in b['events'] if v['t']==int(r['fork']) and v['box']==test['events'][-1]['box']]
                    assert seen and seen[0]['score']==float(r['score']),(u,seen)
                    if b['status']=='trigger':
                        assert b['fork']>=int(r['fork'])
                        sources['boundary']=late
            if (native/'input.json').exists():sources['cloud']=native
            result.append(dict(uid=u,i=i,groups={k:str(v) for k,v in sources.items()}))
            if not sources:continue
            row=index[u];cmd=commands[u]
            assert hashlib.sha256(bytes(cmd)).hexdigest()==r['actions_sha']
            run,flat,conf=run_config(Path(row['provenance_path']).with_name('stderr.log'))
            assert conf==test['config']
            ep,mesh,key,_,ds=geo.episode_geometry(row,run)
            assert r['dataset_sha']==ds and run['turn_deg']==30
            goals=[g for g in geo.load_dataset(Path(row['dataset_file']))[0]['goals_by_category'][key]
                   if g['view_points']]
            specs,cam,tilt=sem.camera_and_actions(hs,flat)
            assert cam['hfov']==79 and tilt=={4:30,5:-30}
            sign=(str(mesh),run['turn_deg'],run['forward_m'],run['allow_sliding'],str(cam))
            if sign!=cache:
                if eng is not None:eng.close();eng=None
                cfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
                wide=hs.CameraSensorSpec()
                wide.uuid='wide'
                wide.sensor_type=hs.SensorType.SEMANTIC
                wide.sensor_subtype=hs.SensorSubType.PINHOLE
                wide.position,wide.orientation,wide.resolution,wide.hfov=cam['position'],cam['orientation'],[H,W],F
                cfg.agents[0].sensor_specifications=[*specs,wide]
                cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
                cfg.sim_cfg.gpu_device_id=0
                eng=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
                table=sem.semantic_table(mesh.with_name(mesh.name.replace('.basis.navmesh','.semantic.txt')))
                cache=sign
            m=sem.goal_mapping(eng.semantic_scene,table,goals,row['target_category'])
            assert m['aligned']
            targets=[v['semantic_id'] for v in m['goals']]
            for folder in dict.fromkeys(sources.values()):
                group=[k for k,v in sources.items() if v==folder]
                item=read(folder/'input.json')
                t=item['fork']
                assert item['uid']==u and item['action_hash']==r['actions_sha'] and item['dataset_hash']==ds
                maskpath=folder/'perception/mask.png'
                assert geo.checksum(maskpath)==item['mask_sha256']
                mask=cv2.imread(str(maskpath),0)>0
                z=np.load(folder/'views/current.npz')['depth']
                assert hashlib.sha256(z.tobytes()).hexdigest()==item['depth_sha256']
                valid=mask & np.isfinite(z) & (z>=.5) & (z<5)
                observed=online(item['box_xyxy'],mask,valid)
                if 'boundary' in group:assert observed['edges']
                assert max(check_start(eng,ep))<1e-5
                agent=eng.get_agent(0)
                history={}
                for j,act in enumerate(cmd[:t]):
                    if j>=t-12:
                        history[j]=eng.get_sensor_observations()['semantic'].copy()
                    apply(agent,act,tilt)
                obs=eng.get_sensor_observations()
                assert hashlib.sha256(obs['rgb'][:,:,:3].tobytes()).hexdigest()==item['rgb_sha256'],(u,t)
                base=agent.get_state()
                for n in ('rgb','semantic','wide'):
                    c=base.sensor_states[n]
                    assert np.linalg.norm(c.position-item['camera_position'])<1e-5
                    assert min(np.linalg.norm(s*np.array(sem.q_wxyz(c.rotation))-item['camera_wxyz']) for s in (1,-1))<1e-5
                native_label=obs['semantic'].copy()
                extension=obs['wide'].copy()
                agreement=float((native_label==extension[240:720,320:960]).mean())
                assert agreement>.995,(u,t,agreement)
                hits={k:int((native_label[valid]==k).sum()) for k in targets}
                sid=max(hits,key=hits.get)
                dominant=int(np.bincount(native_label[valid].astype(int)).argmax())
                if 'original' in group:
                    assert sum(hits.values())==int(r['valid_hit'])
                d=a.out/(i+'_'+group[0])
                d.mkdir()
                sample=dict(i=i,uid=u,group=group,t=t,source=str(folder),target=row['target_category'],
                            source_rgb=item['rgb_sha256'],online=observed,box=item['box_xyxy'],score=item['score'],
                            prior_fork=int(r['fork']),median_depth=float(np.median(z[valid])),native_wide_agreement=agreement,
                            n=int(valid.sum()),target_hit=sum(hits.values()),max_hit=hits[sid],best_goal=sid if hits[sid] else None,
                            dominant=dominant,dominant_category=table.get(dominant,{}).get('category'),probes=[])
                if dominant>0:
                    sample['dominant_seam']=linked_labels(native_label,extension,dominant,valid,observed['edges'])
                if hits[sid]:
                    sample.update(seam=linked_labels(native_label,extension,sid,valid,observed['edges']),
                                  now=pose_quality(native_label,sid),
                                  history={k:pose_quality(v,sid) for k,v in history.items()})
                # Probe the predicted direction for every boundary candidate, irrespective of labels.
                # Additional orientations form a finite, explicitly privileged, same-position diagnostic.
                actions=observed['actions']
                if observed['edges']:
                    assert cv2.imwrite(str(d/'before.png'),obs['rgb'][:,:,2::-1])
                    variants=[actions]+[[a for a in (yaw,pitch) if a] for yaw in (None,2,3) for pitch in (None,4,5)]
                    if a.sweep:
                        variants.extend(([2]*yaw if yaw>0 else [3]*(-yaw))+
                                        ([4]*pitch if pitch>0 else [5]*(-pitch))
                                        for yaw in range(-5,7) for pitch in range(-2,3))
                    for seq in dict.fromkeys(map(tuple,variants)):
                        if not seq:continue
                        agent.set_state(base,False,False)
                        for act in seq:apply(agent,act,tilt)
                        assert np.linalg.norm(agent.get_state().position-base.position)<1e-6
                        after=eng.get_sensor_observations()
                        pred=list(seq)==actions
                        rec=dict(actions=seq,planned=pred)
                        if pred:
                            assert cv2.imwrite(str(d/'after.png'),after['rgb'][:,:,2::-1])
                            rec['rgb_sha256']=hashlib.sha256(after['rgb'][:,:,:3].tobytes()).hexdigest()
                        if hits[sid]:rec.update(pose_quality(after['semantic'],sid))
                        sample['probes'].append(rec)
                write(d/'event.json',sample)
                print(i,u,t,group,round(agreement,6),sample['target_hit'],flush=True)
        write(a.out/'roster.json',result)
    finally:
        if eng is not None:eng.close()


if __name__=='__main__':
    main()
