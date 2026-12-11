"""Select one original episode per scene blind to outcome, retain original action and body geometry."""
import argparse
import collections
import csv
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import sys

SEED='ch4-history-natural-20-blind-20261212-v1'
NAMED=('bxsVRursffK:16','bxsVRursffK:52','bxsVRursffK:81','bxsVRursffK:83','p53SfW6mjZe:91','p53SfW6mjZe:50','p53SfW6mjZe:49','p53SfW6mjZe:42','wcojb4TFT35:7','wcojb4TFT35:81','mv2HUxq3B53:96','mv2HUxq3B53:35','DYehNKdT76V:26','qyAac8rV8Zk:90')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def save(path,data):
    with path.open('x') as f:json.dump(data,f,indent=2,sort_keys=True,allow_nan=False)


def csv_rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def past_ids(root,split):
    paths=[root/'named_review_20261207/trace/episodes.json.gz',root/'diagnostics/stage_c_module_sample_01/pilot.csv',root/'diagnostics/independent_motion_sample_01/pilot.csv',root/'diagnostics/stage_c_frontier_visual_02/panels.json',split/'frontier_blind_seal_v1/manifest.json']
    grouped=collections.defaultdict(set)
    for u in NAMED:grouped[u].add('explicit_conversation_named')
    for p in paths:
        if p.suffix=='.gz':uids=list(json.load(gzip.open(p,'rt')))
        elif p.suffix=='.csv':uids=[r['episode_uid'] for r in csv_rows(p)]
        elif p.name=='manifest.json':uids=[r['uid'] for r in json.loads(p.read_text())['cohort']]
        else:uids=[r['episode_uid'] for r in json.loads(p.read_text())]
        for u in uids:grouped[u].add(str(p))
    return {k:sorted(v) for k,v in grouped.items()},{str(p):sha(p) for p in paths}


def register(root,split,out):
    master=root/'data/episode_master_index.csv';rows=csv_rows(master);episodes={x['episode_uid']:x for x in rows};assert len(rows)==len(episodes)==2000
    excluded,sources=past_ids(root,split);scenes=sorted(set(z['scene_id'] for z in rows));assert len(scenes)==20
    unknown=set(excluded)-set(episodes)
    if unknown:raise ValueError(('Noncanonical earlier identity',sorted(unknown)))
    out.mkdir(parents=True,exist_ok=False);owners=[];pool_counts={};rank=lambda scene,uid:hashlib.sha256(f'{SEED}|{scene}|{uid}'.encode()).hexdigest()
    for scene in scenes:
        pool=[z['episode_uid'] for z in rows if z['scene_id']==scene and z['episode_uid'] not in excluded];pool_counts[scene]=len(pool);u=min(pool,key=lambda key:(rank(scene,key),key));owners.append(dict(uid=u,scene=scene,rank_sha256=rank(scene,u),source_identity_sha256=episodes[u]['dataset_row_sha256']))
    save(out/'exclusion_identities.json',dict(sources=sources,excluded=excluded));save(out/'registration.json',dict(seed=SEED,master_sha256=sha(master),original_records=2000,physical_scenes=20,known_prior_overlap_excluded=len(excluded),exclusions_sha256=sha(out/'exclusion_identities.json'),eligible_per_scene=pool_counts,choice_rule='Lowest SHA-256(seed|scene|uid) among eligible identities in each scene; fixed before reading original frame, action or geometry. Never replace a selected identity.',chosen=owners));print('SEALED',sha(out/'registration.json'),len(excluded),flush=True)


def attach(root,split,out):
    runtime=root/'experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json'
    archived_run=json.loads((root/'diagnostics/full_opportunities_01/run.json').read_text())
    sys.path[:]=[str(Path(__file__).parent),*filter(None,json.loads(runtime.read_text())['paths'])]
    import habitat_sim as hs
    if str(Path(hs.__file__).resolve())!=archived_run['habitat_sim_path']:raise ValueError('Wrong historical Habitat-Sim import')
    import numpy as np
    from habitat.tasks.nav.nav import HeadingSensor
    from habitat.utils.geometry_utils import quaternion_from_coeff
    sys.path.insert(0,str(root/'scripts'));import replay_full_opportunities as native
    regs=json.loads((out/'registration.json').read_text());master=root/'data/episode_master_index.csv';assert sha(master)==regs['master_sha256'];rows={r['episode_uid']:r for r in csv_rows(master)};selected=[rows[q['uid']] for q in regs['chosen']];folder=out/'evidence_native025';folder.mkdir(exist_ok=False)
    archived=root/'diagnostics/full_opportunities_01/episodes.jsonl';wanted={r['episode_uid'] for r in selected};archive={}
    with archived.open() as f:
        for line_no,line in enumerate(f,1):
            z=json.loads(line)
            if z['episode_uid'] in wanted:
                archive[z['episode_uid']]=dict(line=line_no,actions_sha=z['actions_sha256'],config_sha=z['config_sha256'],row_sha=z['episode_row_sha256'],path_length=z['replay_path_length_m'])
    assert set(archive)==wanted
    emitted={};step_re=re.compile(rb'^Step: (\d+) \| Mode: ([\w-]+) \| Action: ([0-5])')
    by=collections.defaultdict(list)
    for r in selected:by[r['stdout_path']].append(r)
    for name,group in by.items():
        with Path(name).open('rb') as f:
            stream=enumerate(f,1);current=1
            for r in sorted(group,key=lambda x:int(x['stdout_start_line'])):
                first=int(r['stdout_start_line']);stop=int(r['stdout_stats_line']);sl=itertools.islice(stream,first-current,stop-current+1);current=stop+1;actions=[]
                for no,raw in sl:
                    m=step_re.match(raw.strip())
                    if m:actions.append(dict(t=int(m[1]),mode=m[2].decode(),action=int(m[3]),stdout_lf=no))
                if not actions or [u['t'] for u in actions]!=list(range(len(actions))):raise ValueError('Nonconsecutive policy steps '+r['episode_uid'])
                h=hashlib.sha256(bytes(a['action'] for a in actions)).hexdigest();assert archive[r['episode_uid']]['actions_sha']==h
                emitted[r['episode_uid']]=actions
    engine=native.EngineCache(hs);entries=[]
    try:
        for spec,r in zip(regs['chosen'],selected):
            uid=r['episode_uid'];actions=emitted[uid];outdir=folder/uid.replace(':','_');outdir.mkdir();img=Path(r['image_dir']);stderr=Path(r['provenance_path']).with_name('stderr.log');run,flat,cfg=native.run_config(stderr);ep,mesh,_,_,ds_sha=native.geometry.episode_geometry(r,run);s=archive[uid];assert hashlib.sha256(json.dumps(ep,sort_keys=True).encode()).hexdigest()==s['row_sha'];assert ds_sha and s['row_sha']==r['dataset_row_sha256'] and cfg['extracted_block_sha256']==s['config_sha'];eng=engine.get(r,ep,mesh,run,flat,s['config_sha']);err,rot=native.check_start(eng,ep);assert err<1e-5 and rot<1e-5
            state=eng.get_agent(0);q0=quaternion_from_coeff(ep['start_rotation']);poses=[];pitch=0.;tilt={4:float(flat['habitat.task.actions.look_up.tilt_angle']),5:-float(flat['habitat.task.actions.look_down.tilt_angle'])};frames=[]
            for t,a in enumerate(actions):
                p=img/f'{t}.jpg';assert p.is_file() and p.stat().st_size>0;frames.append(dict(t=t,bytes=p.stat().st_size,sha256=sha(p)))
                s0=state.get_state();q=s0.rotation;heading=float(HeadingSensor._quat_to_xy_heading(None,q.inverse()*q0)[0]);poses.append(dict(t=t,xyz=s0.position.tolist(),rotation_xyzw=[q.x,q.y,q.z,q.w],compass_radians=heading,camera_tilt_degrees_from_source_actions=pitch));n=a['action']
                if n in (1,2,3):state.act(n)
                elif n in tilt:pitch+=tilt[n]
            all_xyz=np.asarray([v['xyz'] for v in poses]+[state.get_state().position.tolist()],dtype=float);length=float(np.linalg.norm(np.diff(all_xyz,axis=0),axis=1).sum());delta=abs(length-archive[uid]['path_length']);assert delta<.01
            af=outdir/'actions.jsonl';pf=outdir/'pre_action_poses.jsonl';ff=outdir/'frames.jsonl'
            for f,items in [(af,actions),(pf,poses),(ff,frames)]:
                with f.open('x') as stream:
                    for item in items:stream.write(json.dumps(item,allow_nan=False)+'\n')
            record=dict(**spec,episode_uid=uid,scene_id=r['scene_id'],episode_id=r['episode_id'],row_index=int(r['episode_id']),raw_episode_id=r['raw_episode_id'],target_category=r['target_category'],source_group=r['source_group'],run_ordinal=int(r['run_ordinal']),index_basis=r['identity_basis'],image_dir=str(img),original_action_lf_range=[actions[0]['stdout_lf'],actions[-1]['stdout_lf']],stdout_archive_lf_range=[int(r['stdout_start_line']),int(r['stdout_end_line'])],stdout_path=r['stdout_path'],image_frame_manifest=str(ff),image_manifest_sha256=sha(ff),actions_jsonl=str(af),action_records_sha256=sha(af),action_bytes_sha256=archive[uid]['actions_sha'],poses_jsonl=str(pf),poses_sha256=sha(pf),measured_geometry_archive=str(archived),measured_geometry_archive_lf=archive[uid]['line'],visual_scene=str(mesh.with_suffix('.glb')),navmesh=str(mesh),navmesh_sha256=sha(mesh),dataset_file=r['dataset_file'],source_sha256=ds_sha,start_position=ep['start_position'],start_rotation=ep['start_rotation'],config_stderr=str(stderr),config_evidence=cfg,geometry_path_crosscheck_delta_m=delta,provenance_path=r['provenance_path'],suite_manifest_path=r['suite_manifest_path'],source_root=r['source_root'],policy_sha256_recorded=r['policy_sha256'],policy_sha256_inferred=r['policy_sha256_inferred'],upstream_commit_recorded=r['upstream_commit_recorded'],adapter_commit_recorded=r['adapter_commit_recorded'],qwen_snapshot_recorded=r['qwen_snapshot_recorded'],geometry_notes='No renderer, physics disabled, body movement from native historical actions; pitch accumulated from configured sensor actions. t means pre-action observation. No privileged target or final metric in action/frame/pose outputs.')
            entries.append(record);print('ATTACH',uid,len(actions),flush=True)
    finally:engine.close()
    save(out/'manifest.json',dict(registration_sha256=sha(out/'registration.json'),native_geometry_archive_sha256=sha(archived),habitat_sim_origin=hs.__file__,historical_runtime_sha256=sha(runtime),entries=entries,body_replay_source_sha256={str(p):sha(p) for p in [Path(native.__file__),Path(native.motion.__file__),Path(native.geometry.__file__)]}));print('COMPLETE',sha(out/'manifest.json'),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['seal','attach']);ap.add_argument('archive',type=Path);ap.add_argument('split',type=Path);ap.add_argument('out',type=Path);a=ap.parse_args();(register if a.mode=='seal' else attach)(a.archive,a.split,a.out)

