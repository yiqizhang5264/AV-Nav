"""Registered short-horizon Habitat route probe. No task STOP or semantic control."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import ch4_view_route as route
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "run", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    deployed = Path("/home/zyq/BeliefMapNav-repro/c9800d0-gpu0-vqa-v2-fa7d56b")
    hist = args.root/"experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json"
    sys.path[:] = [str(deployed), str(args.root/"checkout/beliefmapnav_failure_research/scripts"),
                   str(args.root/"named_review_20261207/scripts"), *filter(None,json.loads(hist.read_text())["paths"])]
    import habitat_sim as hs
    import numpy as np
    import torch
    from habitat.sims.habitat_simulator.habitat_simulator import HabitatSimDepthSensor
    from habitat.tasks.nav.nav import HeadingSensor
    from habitat.utils.geometry_utils import quaternion_from_coeff, quaternion_rotate_vector
    from vlfm.policy.utils.pointnav_policy import WrappedPointNavResNetPolicy
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from replay_full_opportunities import check_start,run_config
    from restore_native_sensor_snapshot import apply
    from replay_blacklist_pointnav import original_method,PINNED,WEIGHT
    import quaternion, math, cv2, time, random, subprocess
    random.seed(0); np.random.seed(0); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True

    uid = "p53SfW6mjZe:42"
    idx = next(r for r in geo.read_csv(args.root/"data/episode_master_index.csv") if r["episode_uid"] == uid)
    run, flat, config = run_config(Path(idx["provenance_path"]).with_name("stderr.log"))
    ep, mesh, _, groups, dsha = geo.episode_geometry(idx,run)
    views = {v["name"]:v for v in json.loads((args.run/"views/views.json").read_text())}
    render = json.loads((args.run/"views/render.json").read_text())
    with gzip.open(args.root/"diagnostics/module_events_02/timeline.jsonl.gz","rt") as f:
        original = next(r["rows"] for r in map(json.loads,f) if r["episode_uid"]==uid)
    actions = [r["action"] for r in original]
    assert len(actions)==500 and all(r["mode"] != "navigate" for r in original[:263])
    assert hashlib.sha256(bytes(actions)).hexdigest()==render["action_hash"]
    assert dsha==render["dataset_hash"] and hs.__version__.split("+")[0]=="0.2.5"
    for f,expected in PINNED.items():
        assert geo.checksum(deployed/f)==expected, f
    cfg,_ = motion.create_config(hs,idx,ep,mesh,run,flat)
    specs,cam,tilt = sem.camera_and_actions(hs,flat)
    prefix = "habitat.simulator.agents.main_agent.sim_sensors.depth_sensor."
    dp = {k[len(prefix):]:v for k,v in flat.items() if k.startswith(prefix)}
    depth = hs.CameraSensorSpec()
    depth.uuid,depth.sensor_type,depth.sensor_subtype="depth",hs.SensorType.DEPTH,hs.SensorSubType.PINHOLE
    depth.resolution,depth.position,depth.orientation,depth.hfov=[dp["height"],dp["width"]],dp["position"],dp["orientation"],dp["hfov"]
    cfg.agents[0].sensor_specifications=specs+[depth]
    cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
    cfg.sim_cfg.gpu_device_id=0
    eng=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
    agent = eng.get_agent(0)
    start=quaternion_from_coeff(ep["start_rotation"])
    dp_sensor=SimpleNamespace(uuid="depth",min_depth_value=dp["min_depth"],max_depth_value=dp["max_depth"],normalize_depth=dp["normalize_depth"])
    pp="habitat_baselines.rl.policy."
    weights=deployed/flat[pp+"pointnav_policy_path"]
    assert geo.checksum(weights)==WEIGHT
    wrapper=WrappedPointNavResNetPolicy(str(weights))
    act=original_method(deployed,torch,np)
    limit=flat["habitat.task.measurements.success.success_distance"]

    def pose():
        state=agent.get_state()
        local=quaternion_rotate_vector(start.inverse(),state.position-np.asarray(ep["start_position"],dtype=np.float32))
        xy=np.array([-local[2],-local[0]],dtype=np.float32)
        return xy,float(HeadingSensor._quat_to_xy_heading(None,state.rotation.inverse()*start)[0])

    def observe_rgb_hash():
        obs=eng.get_sensor_observations()
        return obs, hashlib.sha256(obs["rgb"][:,:,:3].tobytes()).hexdigest()

    out=args.output
    out.mkdir(exist_ok=False,parents=True)
    v=views['history_262']
    origin=np.array(v['world_position'])
    basis=quaternion.as_rotation_matrix(np.quaternion(*v['camera_wxyz']))
    axis=np.column_stack([-basis[:,2],-basis[:,0]])
    rel=lambda xyz: (np.array(xyz)-origin)@axis
    def save(name,x):
        with (out/name).open("x") as f:
            json.dump(x,f,indent=2,allow_nan=False,default=lambda z:z.tolist())
    def here():
        st=agent.get_state()
        vec=axis.T@(-quaternion.as_rotation_matrix(st.rotation)[:,2])
        return rel(st.position),math.degrees(math.atan2(vec[1],vec[0]))
    f=320/math.tan(math.radians(dp['hfov']/2))
    yy,xx=np.indices((480,640))
    grid=np.stack([(xx+.5-320)/f,(240-yy-.5)/f,-np.ones_like(xx)],axis=2).astype(np.float32)
    obsmap=np.zeros((route.N,route.N),np.uint8)
    visited=np.zeros_like(obsmap)
    known=np.zeros_like(obsmap)
    banned=np.zeros_like(obsmap)
    def camera():
        cam=agent.get_state().sensor_states['rgb']
        return cam.position.astype(float),quaternion.as_rotation_matrix(cam.rotation)
    history=[]
    def integrate(obs):
        # Project observed depth on the current floor. Mark free projected
        # rays up to the first observed surface, and separately inflate hits.
        t,R=camera()
        if abs(t[1]-origin[1]-.88)>.12:
            return
        xyz=rel(t)
        depth=obs['depth'][::5,::4]
        dirs=grid[::5,::4]@R.T
        hit=dirs*np.minimum(depth,5.)[...,None]
        height=t[1]-origin[1]+hit[...,1]
        if np.linalg.norm(xyz)<5:
            history.append((xyz,t[1]-origin[1],np.column_stack([R.T@axis,R[1,:]]),obs["depth"][::4,::4].copy()))
        mask=np.isfinite(depth)&(depth>=.5)
        selected=mask&(depth<5.)&(height>=.5)&(height<=.88)
        blocked=np.rint((xyz+hit[selected]@axis)/route.CELL).astype(int)+route.O
        ok=((blocked>=0)&(blocked<route.N)).all(axis=1)
        obsmap[tuple(blocked[ok].T)]=1
        # One observed ray per sampled column, near horizontal when possible.
        center=np.abs(dirs[...,1])+np.where(mask,0,5)
        cols=np.arange(depth.shape[1])
        rows0=center.argmin(axis=0)
        pixels=hit[rows0,cols][mask[rows0,cols]]
        for e in np.rint((xyz+pixels@axis)/route.CELL).astype(int)+route.O:
            cv2.line(known,route.cell(xyz)[::-1],tuple(e[::-1]),1,1)
        cv2.circle(visited,route.cell(xyz)[::-1],3,1,-1)
    def feasible():
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))
        obstacles=cv2.dilate(obsmap,kernel)
        # Previously traversed body centres have direct evidence of occupancy-free space.
        return (((known>0)&(obstacles==0))|((visited>0)&(obsmap==0)))&(banned==0)
    begin=time.monotonic()
    try:
        assert max(check_start(eng,ep))<1e-5
        prefix_m=0.
        for action in actions[:262]:
            integrate(eng.get_sensor_observations())
            before=agent.get_state().position.copy()
            apply(agent,action,tilt)
            prefix_m+=float(np.linalg.norm(agent.get_state().position-before))
        obs,rgb=observe_rgb_hash()
        assert rgb==v["rgb_sha256"]
        assert hashlib.sha256(obs['depth'].tobytes()).hexdigest()==v["depth_sha256"]
        assert np.linalg.norm(here()[0])<1e-5 and abs(here()[1])<1e-3
        assert tilt[5]==-30 and tilt[4]==30
        integrate(obs)
        maskfile=args.run/'perception/history_262_yolov7_0_mask.png'
        mask=(cv2.imread(str(maskfile),0)>0)&(obs['depth']>=.5)&(obs['depth']<=5)
        t,R=camera()
        surface=t+(grid[mask]*obs['depth'][mask,None])@R.T
        assert len(surface)>20
        center=rel(np.median(surface,axis=0))
        np.savez_compressed(out/'prefix.npz', known=known,free=feasible(),occupied=obsmap,visited=visited,
          xy=np.array([v0[0] for v0 in history]),h=np.array([v0[1] for v0 in history]), mat=np.array([v0[2] for v0 in history]),
          z=np.stack([v0[3] for v0 in history]),ray=grid[::4,::4], surface=np.c_[rel(surface),surface[:,1]-origin[1]])
        save("manifest.json",dict(uid=uid,t=262,action_hash=render['action_hash'],dataset=dsha,t262_rgb=rgb,t262_depth=v['depth_sha256'],config=config,frames=len(history),commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
    finally:
        eng.close()

if __name__=='__main__':
    main()
