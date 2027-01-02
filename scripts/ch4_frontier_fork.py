"""Replay a matched frontier commitment with the deployed depth PointNav on CPU.
Pass a table read from the archived projection. Semantic GT is logged after
each decision, never passed to PointNav. No calls to existing model services.
"""
import argparse, os, json, hashlib, sys, subprocess, math
from pathlib import Path
from types import SimpleNamespace as NS

def read(f):return json.loads(f.read_bytes())
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 p=argparse.ArgumentParser()
 for k in ['root','episode','output','frontiers']:p.add_argument(k,type=Path)
 p.add_argument('--start',type=int,required=True)
 p.add_argument('--limit',type=int,default=24)
 a=p.parse_args()
 w=a.episode/'workspace'
 a.output.mkdir(exist_ok=False)
 os.chdir(a.output)
 src=a.root/'checkout/beliefmapnav_failure_research/scripts'
 hist=a.root/'experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json'
 sys.path[:]=[str(w),str(src),*filter(None,read(hist)['paths'])]
 import numpy as np, torch, cv2, habitat_sim as hs
 from PIL import Image
 from habitat.sims.habitat_simulator.habitat_simulator import HabitatSimDepthSensor
 from habitat.tasks.nav.nav import HeadingSensor
 from habitat.utils.geometry_utils import quaternion_from_coeff,quaternion_rotate_vector
 from vlfm.policy.utils.pointnav_policy import WrappedPointNavResNetPolicy
 import probe_action_geometry as geo
 import probe_habitat_motion as motion
 import probe_semantic_windows as sem
 from restore_native_sensor_snapshot import apply
 from replay_full_opportunities import run_config
 from restore_pointnav_cpu import cpu_method, WEIGHT
 torch.set_num_threads(1);cv2.setNumThreads(1)
 ident=read(a.episode/'identity.json')
 uid=ident['scene']+':'+str(ident['row_index'])
 row=next(y for y in geo.read_csv(a.root/'data/episode_master_index.csv') if y['episode_uid']==uid)
 run,flat,_=run_config(Path(row['provenance_path']).with_name('stderr.log'))
 ep,mesh,key,groups,checksum=geo.episode_geometry(row,run)
 assert ident['shard_sha256']==checksum
 cfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
 specs,cam,tilt=sem.camera_and_actions(hs,flat)
 dp='habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.'
 props={k[len(dp):]:v for k,v in flat.items() if k.startswith(dp)}
 depth=hs.CameraSensorSpec()
 depth.uuid,depth.sensor_type,depth.sensor_subtype='depth',hs.SensorType.DEPTH,hs.SensorSubType.PINHOLE
 depth.resolution,depth.position,depth.orientation,depth.hfov=[props['height'],props['width']],props['position'],props['orientation'],props['hfov']
 cfg.agents[0].sensor_specifications=specs+[depth]
 cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
 cfg.sim_cfg.gpu_device_id=0
 ds=NS(uuid='depth',min_depth_value=props['min_depth'],max_depth_value=props['max_depth'],normalize_depth=props['normalize_depth'])
 policy='habitat_baselines.rl.policy.'
 weights=w/flat[policy+'pointnav_policy_path']
 assert geo.checksum(weights)==WEIGHT
 model=WrappedPointNavResNetPolicy(str(weights),device='cpu')
 act=cpu_method(w/'vlfm/policy/base_objectnav_policy.py',torch,np)
 pre=[json.loads(s) for s in (a.episode/'prefix.jsonl').read_bytes().splitlines()]
 qstart=quaternion_from_coeff(ep['start_rotation'])
 arms=read(a.frontiers)
 report=dict(uid=uid,t=a.start,commit=subprocess.check_output(['git','-C',str(Path(__file__).resolve().parent),'rev-parse','HEAD'],text=True).strip(),
             input_path=str(a.episode),arm_config=arms,weights=WEIGHT,ds=checksum,step_cap=a.limit,check={},arms={})
 eng=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
 try:
  ag=eng.get_agent(0)
  distance=geo.distance_query(hs,eng.pathfinder,np.concatenate([g[2] for g in groups]))
  def pose():
   st=ag.get_state()
   local=quaternion_rotate_vector(qstart.inverse(),st.position-np.asarray(ep['start_position'],dtype=np.float32))
   return np.array([-local[2],-local[0]],np.float32),float(HeadingSensor._quat_to_xy_heading(None,st.rotation.inverse()*qstart)[0])
  def sample():
   view=eng.get_sensor_observations()
   rgb=np.ascontiguousarray(view['rgb'][None,:,:,:3])
   return view,rgb[0],sha(str((rgb.dtype.str,rgb.shape)).encode()+rgb.tobytes())
  for letter,(xx,yy,desired) in arms.items():
   initial=ag.get_state()
   initial.position,initial.rotation,initial.sensor_states=ep['start_position'],ep['start_rotation'],{}
   ag.set_state(initial,True)
   for t,o in enumerate(pre[:a.start]):
    if t>=a.start-12 and not report['arms']:
     view,rgb,h=sample()
     assert h==o['pre']['rgb'],t
     report['check'][str(t)]=h
     Image.fromarray(rgb).save('pre_%d.png'%t)
    apply(ag,o['action'],tilt)
   model.reset()
   state=NS(_pointnav_policy=model,_depth_image_shape=tuple(flat[policy+'depth_image_shape']),
           _pointnav_stop_radius=flat[policy+'pointnav_stop_radius'],_policy_info={},_last_goal=np.array([np.inf,np.inf]),
           _stop_action=torch.tensor([[0]]))
   aim=np.array([xx,yy])
   route=[];arrival=None;aligned=None
   for j in range(a.limit+15):
    xy,yaw=pose()
    view,rgb,h=sample()
    if not j:assert h==pre[a.start]['pre']['rgb']
    rho=float(np.linalg.norm(xy-aim))
    if rho<=.5 and arrival is None:arrival=j
    if arrival is None:
     state._num_steps=a.start+j
     d=HabitatSimDepthSensor.get_observation(ds,{'depth':view['depth']})
     state._observations_cache=dict(robot_xy=xy,robot_heading=yaw,nav_depth=torch.from_numpy(d[None]))
     with torch.inference_mode():action=int(act(state,aim,stop=False).item()) if j<a.limit else None
     phase='pointnav'
    else:
     delta=(desired-np.degrees(yaw)+180)%360-180
     if abs(delta)<15.001 and aligned is None:aligned=j
     if aligned is None:action=2 if delta>0 else 3;phase='align'
     else:action=2 if j<aligned+11 else None;phase='heading' if j==aligned else 'scan'
    st=ag.get_state()
    name=letter+'_%02d'%j
    Image.fromarray(rgb).save(name+'.png',compress_level=1)
    Image.fromarray(view['semantic'].astype('uint16')).save(name+'_ids.png',compress_level=1)
    np.save(name+'_depth',view['depth'].astype(np.float16))
    route.append(dict(name=name,t=j+a.start,phase=phase,rho=rho,xy=xy.tolist(),yaw=float(np.degrees(yaw)),hash=h,
                      world=st.position.tolist(),legal=float(distance(st.position)),action=action))
    if not action:break
    apply(ag,action,tilt)
   report['arms'][letter]=dict(arrival=arrival,aligned=aligned,route=route)
   print(letter,arrival,aligned,len(route),round(route[-1]['rho'],3),flush=True)
 finally: eng.close()
 with open('result.json','x')as f:json.dump(report,f)
if __name__=='__main__':main()
