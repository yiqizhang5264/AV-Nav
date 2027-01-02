"""Post-episode, read-only HM3D instance check. No output is accessible to the policy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def geometric_identity(sem, scene, table, goals, target, np):
    """Supplementary offline check. No assumed offset between two HM3D ID sets."""
    import re
    evidence=[]
    remapped=[]
    used=set()
    for g in goals:
        label=g['object_name'].rsplit('_',1)[0]
        matches=[]
        for obj in scene.objects:
            if obj is None or obj.category is None:
                continue
            k=int(obj.semantic_id)
            if (sem.name_key(table.get(k,{}).get('category',''))!=sem.name_key(label)
                  or sem.name_key(obj.category.name())!=sem.name_key(label)
                  or re.search(r'(?:^|_)'+str(k)+r'$',str(obj.id)) is None):
                continue
            err=float(np.linalg.norm(np.asarray(g['position'])-np.asarray(obj.aabb.center)))
            matches.append((err,k))
        hits=[(e,k) for e,k in matches if e<.01]
        print('same class, center distances in metres',g['object_name'],sorted(matches)[:3],flush=True)
        if len(hits)!=1 or hits[0][1] in used:
            evidence.append(dict(archived_id=g['object_id'],runtime_id=None,label=label,
                                 all_candidates=matches))
            continue
        err,k=hits[0]
        used.add(k)
        evidence.append(dict(archived_id=g['object_id'],runtime_id=k,center_error_m=err,
                             label=label,all_candidates=matches))
        remapped.append(dict(g,object_id=k,object_name=label+'_'+str(k)))
    if len(remapped)!=len(goals):
        # Preserve the class histogram but never turn partial ID matches into goal labels.
        return dict(aligned=False,goals=[],geometric_identity=evidence)
    result=sem.goal_mapping(scene,table,remapped,target)
    return dict(result,geometric_identity=evidence)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('episode',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--frames',type=Path,help='Export byte-verified key RGBs absent from the review camera record')
    parser.add_argument('--last-review-only', action='store_true',
                        help='Only verify the last review cameras, using unit quaternions for angular distance')
    parser.add_argument('--audit-centers',action='store_true',
                        help='Separately check numeric ID mismatches against exact class and 3D center')
    parser.add_argument('--all-steps', action='store_true',
                        help='Inspect every pre-action image against the recorded RGB hashes. No image export.')
    args=parser.parse_args()
    if args.all_steps and (args.frames or args.last_review_only):
        parser.error('--all-steps is a numeric audit only and cannot be combined with view selection')
    root,episode=args.root,args.episode
    src=root/'checkout/beliefmapnav_failure_research/scripts'
    hist=root/'experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json'
    sys.path[:]=[str(src),*filter(None,read(hist)['paths'])]
    import numpy as np
    import habitat_sim as hs
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from replay_full_opportunities import run_config
    from PIL import Image

    rc=read(episode/'exit.json')['returncode']
    ident=read(episode/'identity.json')
    uid=ident['scene']+':'+str(ident['row_index'])
    row=next(v for v in geo.read_csv(root/'data/episode_master_index.csv') if v['episode_uid']==uid)
    run,flat,_=run_config(Path(row['provenance_path']).with_name('stderr.log'))
    ep,mesh,key,groups,ds=geo.episode_geometry(row,run)
    assert ds==ident['shard_sha256'] and ep['start_position']==ident['start_position']
    assert ep['start_rotation']==ident['start_rotation'] and ep['object_category']==ident['category']
    goals=[g for g in geo.load_dataset(Path(row['dataset_file']))[0]['goals_by_category'][key] if g['view_points']]
    views=np.concatenate([v for _,_,v in groups])
    pre=[json.loads(line)for line in (episode/'prefix.jsonl').read_bytes().splitlines()]
    actions=[v['action']for v in pre]
    assert (actions[-1]==0 or len(actions)==500) and 0 not in actions[:-1]
    events=[json.loads(line)for line in (episode/'active/events.jsonl').read_bytes().splitlines()]
    obs=[v for v in events if v['event']=='obs']
    assert [o['t']for o in obs]==[p['t']for p in pre]==list(range(len(actions)))
    shots={v['t']:episode/'active'/(v['name']+'.png') for v in events if v['event']=='exposure'}
    for v in events:
        if v['event']=='signal' and v['info'].get('folder'):
            shots[v['t']]=episode/'active/signal'/Path(v['info']['folder']).name/'current.png'
    reviewed={i['t']:i['bbox']for e in events if e['event']=='review_request' for i in e['views']}
    steps=set(shots)|{0,len(actions)-1}|{o['t'] for o in obs if o['boxes']}
    entry=next((o['t']for o in obs if o['native_cloud']),None)
    if entry is not None:steps.add(entry)
    if args.frames:
        args.frames.mkdir(exist_ok=False)
        steps.update(v['t'] for v in events if v['event'] in
                     ('round','station_failure','return_to_native','orientation_device'))
    norms = []
    if args.all_steps:
        steps = set(range(len(actions)))
    if args.last_review_only:
        assert not args.frames
        last = next(e for e in reversed(events) if e['event']=='review_request')
        reviewed = {v['t']:v['bbox'] for v in last['views']}
        steps = set(reviewed)
        assert len(steps)==len(last['views']) and steps.issubset(shots)
    if args.last_review_only or args.all_steps:
        # A raw dot product is a cosine only for unit vectors. Keep the same
        # 1e-6 position and rotation gates, and also reject norm corruption.
        raw_quat = sem.q_wxyz
        def unit(q):
            v = np.asarray(raw_quat(q), dtype=np.float64)
            n = float(np.linalg.norm(v))
            assert np.isfinite(n) and abs(n-1.)<1e-4, 'invalid quaternion'
            norms.append(n)
            return (v/n).tolist()
        sem.q_wxyz = unit
    specs,cam,tilt=sem.camera_and_actions(hs,flat)
    assert cam['hfov']==79 and tilt=={4:30,5:-30}
    cfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
    cfg.agents[0].sensor_specifications=specs
    cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
    cfg.sim_cfg.gpu_device_id=0
    table=sem.semantic_table(mesh.with_name(mesh.name.replace('.basis.navmesh','.semantic.txt')))
    eng=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
    try:
        mapping=sem.goal_mapping(eng.semantic_scene,table,goals,row['target_category'])
        if args.audit_centers and not mapping['aligned']:
            raw=mapping
            mapping=geometric_identity(sem,eng.semantic_scene,table,goals,row['target_category'],np)
            mapping['original_identity_check']=raw
        assert mapping['aligned'] or (args.audit_centers and args.last_review_only)
        targets=[v['semantic_id'] for v in mapping['goals']]
        labels={}
        imgs,_,frames,poses,distance=sem.observe(hs,eng,ep,actions,steps,views,tilt,retain_labels=labels)
        terminal=distance(poses[-1])
        path_m=float(np.linalg.norm(np.diff(poses,axis=0),axis=1).sum())
    finally:
        if args.last_review_only or args.all_steps:
            sem.q_wxyz = raw_quat
        eng.close()
    rows=[]
    for t in sorted(steps):
        label=labels[t]
        image=np.ascontiguousarray(imgs[t][None])
        exact=sha(str((image.dtype.str,image.shape)).encode()+image.tobytes())==pre[t]['pre']['rgb']
        if args.frames and exact and t not in shots:
            with (args.frames/f"t{t}.png").open('xb') as out:
                Image.fromarray(image[0]).save(out,format='PNG')
        diff=None
        if t in shots:
            with Image.open(shots[t])as f:original=np.asarray(f)
            assert sha(str((original.dtype.str,original[None].shape)).encode()+original.tobytes())==pre[t]['pre']['rgb']
            diff=float(np.abs(original.astype(float)-image[0].astype(float)).mean())
        if args.last_review_only:
            assert exact and diff==0, 'RGB replay is not byte-identical'
        def inspect_box(box):
            l,h,r,b=np.rint(box).astype(int)
            roi=label[max(0,h):min(480,b),max(0,l):min(640,r)]
            ids,count=np.unique(roi,return_counts=True)
            top=sorted(zip(ids.tolist(),count.tolist()),key=lambda a:-a[1])[:4]
            return dict(xyxy=[int(a)for a in (l,h,r,b)],n=int(roi.size),
                        hits=({sid:int((roi==sid).sum())for sid in targets if (roi==sid).any()}
                              if mapping['aligned'] else None),
                        top=[[sid,table.get(sid,{}).get('category'),n]for sid,n in top])
        instances=[]
        for sid in targets:
            y,x=np.nonzero(label==sid)
            if not len(x):continue
            instances.append(dict(sid=sid,pixels=len(x),bounds=[int(x.min()),int(y.min()),int(x.max()),int(y.max())],
                edge_pixels_LRTB=[int((x==0).sum()),int((x==639).sum()),int((y==0).sum()),int((y==479).sum())]))
        rows.append(dict(t=t,rgb_exact=exact,mae=diff,goal_instances=instances,
                         raw_boxes=[inspect_box(box)for box,_ in obs[t]['boxes']],
                         review_box=inspect_box(reviewed[t]) if t in reviewed else None,
                         distance=frames[t]['pre_distance_m']))
    meta=dict(uid=uid,cmd=sys.argv,reference_only=True,exit_code=rc,commit=subprocess.check_output(
              ['git','rev-parse','HEAD'],text=True).strip(),version=hs.__version__,gpu=os.getenv('CUDA_VISIBLE_DEVICES'),
              camera=cam,dataset=ds,inputs={str(p):geo.checksum(p)for p in [
                Path(__file__),episode/'prefix.jsonl',episode/'active/events.jsonl',hist,
                src/'probe_action_geometry.py',src/'probe_habitat_motion.py',src/'probe_semantic_windows.py']},
              goal_mapping=mapping,steps=len(actions),path_m=path_m,terminal=terminal,
              n_rgb_exact=sum(r['rgb_exact']for r in rows),n_checked=len(rows),rows=rows)
    if args.last_review_only:
        assert abs(terminal-read(episode/'executed.json')['metrics']['metrics']['distance_to_goal'])<.01
        meta.update(quaternion_norms=norms, last_review_only=True)
    if args.all_steps:
        assert abs(terminal-read(episode/'executed.json')['metrics']['metrics']['distance_to_goal'])<.01
        assert len(rows)==len(actions)
        meta.update(all_steps=True, exact_goal_frames=[z['t'] for z in rows if z['rgb_exact']
                                                       and z['goal_instances']],
                    mismatched_frames=[z['t'] for z in rows if not z['rgb_exact']])
    with args.out.open('x')as f:json.dump(meta,f,indent=1,allow_nan=False)
    print(uid,len(actions),meta['n_rgb_exact'],len(rows),terminal,path_m,flush=True)


if __name__=='__main__':
    main()
