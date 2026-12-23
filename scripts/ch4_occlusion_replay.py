"""Read-only post-terminal RGB-D and semantic verification of one natural episode.

Example: python -B scripts/ch4_occlusion_replay.py RUN EVIDENCE --frames 0 10 12
RUN must be a completed ch4_single_env output, EVIDENCE a fresh directory.
Do not import from the online controller.
"""
import argparse
import hashlib,json,sys,math,os
from pathlib import Path
def read(f):return json.loads(f.read_bytes())
def sha(im):
 a=np.ascontiguousarray(im)
 return hashlib.sha256(str((a.dtype.str,a.shape)).encode()+a.tobytes()).hexdigest()
root=Path('/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research')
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
import magnum as mn
master={r['episode_uid']:r for r in geo.read_csv(root/'data/episode_master_index.csv')}
cache=eng=None
def setup(episode_dir,wide=False):
 global cache,eng,episode,uid,flat,ep,mesh,key,groups,ds,views,pre,actions,obs,targets,agent,table,tilt,cam,events,goals,mapping,row
 episode=Path(episode_dir);uid=read(episode/'executed.json')['uid'];row=master[uid]
 run,flat,_=run_config(Path(row['provenance_path']).with_name('stderr.log'))
 ep,mesh,key,groups,ds=geo.episode_geometry(row,run)
 ident=read(episode/'identity.json')
 assert read(episode/'birth.json')['control']=='live_from_reset'
 assert ds==ident['shard_sha256'] and ep['start_position']==ident['start_position'] and ep['start_rotation']==ident['start_rotation'] and ep['object_category']==ident['category']
 goals=[g for g in geo.load_dataset(Path(row['dataset_file']))[0]['goals_by_category'][key] if g['view_points']]
 views=np.concatenate([v for _,_,v in groups])
 pre=[json.loads(s) for s in (episode/'prefix.jsonl').read_bytes().splitlines()]
 actions=[e['action'] for e in pre]
 events=[json.loads(s) for s in (episode/'active/events.jsonl').read_bytes().splitlines()]
 obs=[e for e in events if e['event']=='obs']
 assert [o['t'] for o in obs]==[r['t'] for r in pre]==list(range(len(actions)))
 specs,cam,tilt=sem.camera_and_actions(hs,flat)
 assert cam['hfov']==79 and tilt=={4:30,5:-30}
 if cache!=(mesh,wide):
  if eng is not None:eng.close()
  for name,typ,sz,fo in [('depth',hs.SensorType.DEPTH,[480,640],79)]+([('wide',hs.SensorType.SEMANTIC,[960,1280],math.degrees(2*math.atan(2*math.tan(math.radians(79/2)))))] if wide else []):
   dep=hs.CameraSensorSpec();dep.uuid,dep.sensor_type,dep.sensor_subtype=name,typ,hs.SensorSubType.PINHOLE
   dep.resolution=sz;dep.position,dep.orientation,dep.hfov=cam['position'],cam['orientation'],fo
   specs.append(dep)
  cfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
  cfg.agents[0].sensor_specifications=specs
  cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
  cfg.sim_cfg.gpu_device_id=0
  table=sem.semantic_table(mesh.with_name(mesh.name.replace('.basis.navmesh','.semantic.txt')))
  eng=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents));cache=(mesh,wide)
 mapping=sem.goal_mapping(eng.semantic_scene,table,goals,row['target_category'])
 assert mapping['aligned']
 targets=[v['semantic_id'] for v in mapping['goals']]
 agent=eng.get_agent(0);initial=agent.get_state()
 initial.position,initial.rotation,initial.sensor_states=ep['start_position'],ep['start_rotation'],{}
 agent.set_state(initial,True)
def act(k):
 if k in (1,2,3): agent.act(k)
 elif k in tilt:
  rot=mn.Quaternion.rotation(mn.Deg(tilt[k]),mn.Vector3.x_axis())
  for sensor in agent._sensors.values():sensor.node.rotation=sensor.node.rotation*rot
 else:assert k==0
def frame(t,hashes=True):
 s=agent.get_state();cs=s.sensor_states['rgb']
 o=eng.get_sensor_observations()
 im=np.ascontiguousarray(o['rgb'][:,:,:3]);z=o['depth'];l=o['semantic']
 entry=dict(t=t,xyz=s.position.tolist(),rot=sem.q_wxyz(s.rotation),cam=cs.position.tolist(),q=sem.q_wxyz(cs.rotation))
 if hashes:
  entry['rgb']=sha(im[None])==pre[t]['pre']['rgb']; entry['depth']=sha(((np.clip(z,.5,5.)-.5)/4.5)[None,:,:,None])==pre[t]['pre']['depth']
 return entry,im,z,l,o

def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('episode',type=Path)
 parser.add_argument('output',type=Path)
 parser.add_argument('--frames',type=int,nargs='*',default=[])
 args=parser.parse_args()
 setup(args.episode.resolve())
 result=read(episode/'executed.json')
 assert result['actions']==actions and (actions[-1]==0 or len(actions)==500)
 assert result['executed_sha256']==hashlib.sha256(bytes(actions)).hexdigest()
 out=args.output.resolve()
 out.mkdir(exist_ok=False,parents=True)
 save=set(args.frames)|{len(actions)-1}
 save.update(e['t'] for e in events if e['event'] in ['probe_end','native_available','trigger','probe_replan','exposure'])
 first=next((o['t'] for o in obs if o['native_cloud']),None)
 if first is not None:save.add(first)
 for event in events:
  if event['event']=='native_bound' and 'yes' in event['votes'].values():
   save.add(event['t']);break
 peak=0
 records=[]
 for t,k in enumerate(actions):
  entry,im,z,l,o=frame(t)
  n=np.bincount(l.ravel());det=obs[t]['boxes'];rows=[]
  entry['boxes']=[]
  for xyxy,score in det:
   x0,y0,x1,y1=map(int,np.rint(xyxy))
   ids,counts=np.unique(l[y0:y1,x0:x1],return_counts=True)
   labels={str(i):dict(label=table.get(int(i),table.get(str(i),{})).get('category','unknown'),
                       pixels=int(npx)) for i,npx in zip(ids,counts)}
   entry['boxes'].append(dict(rect=[x0,y0,x1,y1],score=score,labels=labels))
  for sid in targets:
   if sid>=len(n) or n[sid]<1:continue
   y,x=np.where(l==sid);box=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]
   hits=[]
   for xyxy,sc in det:
    lt,tp,rt,bt=np.rint(xyxy).astype(int)
    h=int((l[tp:bt,lt:rt]==sid).sum())
    if h>0:hits.append(dict(box=[int(q) for q in [lt,tp,rt,bt]],score=round(sc,6),px=h))
   rec=dict(sid=sid,px=int(n[sid]),box=box,median_axial_depth=round(float(np.median(z[y,x])),3),detections=hits)
   rows.append(rec)
   if n[sid]>peak:
    peak=int(n[sid]);best=(t,im.copy())
  entry.update(goals=rows,action=k,phase=obs[t]['phase'],native_cloud=obs[t]['native_cloud'])
  if t in save:Image.fromarray(im).save(out/f't{t}.png')
  records.append(entry)
  if t+1<len(actions):act(k)
 if peak and best[0] not in save:
  Image.fromarray(best[1]).save(out/f't{best[0]}.png')
 audit=dict(uid=uid,steps=len(actions),rgb_match=sum(e['rgb'] for e in records),
            depth_match=sum(e['depth'] for e in records),first_cloud=first,
            peak_t=best[0] if peak else None,peak_visible=peak,visible_frames=sum(bool(e['goals']) for e in records))
 (out/'audit.json').write_text(json.dumps(dict(summary=audit,run=str(episode),ds=ds,mesh=str(mesh),
     goals=mapping,records=records),indent=1))
 print(audit)
 assert audit['steps']==audit['rgb_match']==audit['depth_match'],'replay diverged; audit before use'


if __name__=='__main__':
 try:main()
 finally:
  if eng is not None:eng.close()
