"""RGB-D and episode-relative ideal odometry for a short prefix-conditioned probe."""
import hashlib
import json
import math
import os
from pathlib import Path


def _sha(data):
    return hashlib.sha256(data).hexdigest()


class Replay:
    """Replay recorded actions [0,t), then accept discrete motion actions only."""

    def __init__(self, root, episode, t, out):
        import numpy as np
        import habitat_sim as hs
        import magnum as mn
        import quaternion
        import probe_action_geometry as geo
        import probe_habitat_motion as motion
        import probe_semantic_windows as sem
        from replay_full_opportunities import run_config

        root, episode, out = map(Path, (root, episode, out))
        out.mkdir(parents=True, exist_ok=True)
        dest = out/'sim.json'
        if dest.exists():
            raise FileExistsError(dest)
        if not 0 <= t < 500:
            raise ValueError('Invalid pre-action step')
        ident = json.loads((episode/'identity.json').read_bytes())
        uid = ident['scene']+':'+str(ident['row_index'])
        row = next(r for r in geo.read_csv(root/'data/episode_master_index.csv') if r['episode_uid']==uid)
        run, flat, _ = run_config(Path(row['provenance_path']).with_name('stderr.log'))
        ep, mesh, _, _, ds = geo.episode_geometry(row, run)
        if (ds!=ident['shard_sha256'] or ep['start_position']!=ident['start_position']
                or ep['start_rotation']!=ident['start_rotation'] or ep['object_category']!=ident['category']):
            raise ValueError('Episode identity mismatch')
        with (episode/'prefix.jsonl').open() as f:
            pre = [json.loads(next(f)) for _ in range(t+1)]
        actions = [r['action'] for r in pre[:t]]
        if [r['t'] for r in pre]!=list(range(t+1)) or any(a not in (1,2,3,4,5) for a in actions):
            raise ValueError('Invalid prefix')
        with (episode/'active/events.jsonl').open() as f:
            logged = next(v for v in map(json.loads,f) if v['event']=='obs' and v['t']==t)
        specs, cam, self.tilt = sem.camera_and_actions(hs, flat)
        key = 'habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.'
        dp = {k[len(key):]:v for k,v in flat.items() if k.startswith(key)}
        self.lo, self.hi = dp['min_depth'], dp['max_depth']
        if ((dp['height'],dp['width'],dp['hfov'],self.lo,self.hi)!=(480,640,79,.5,5.)
                or not dp['normalize_depth'] or self.tilt!={4:30,5:-30}
                or not np.allclose(dp['position'],[0,.88,0]) or not np.allclose(dp['orientation'],0)
                or any(dp[k]!=cam[k] for k in ('height','width','hfov','position','orientation'))):
            raise ValueError('Unexpected RGB-D calibration')
        depth = hs.CameraSensorSpec()
        depth.uuid, depth.sensor_type, depth.sensor_subtype = 'depth', hs.SensorType.DEPTH, hs.SensorSubType.PINHOLE
        depth.resolution = [dp['height'],dp['width']]
        depth.position, depth.orientation, depth.hfov = dp['position'],dp['orientation'],dp['hfov']
        cfg, _ = motion.create_config(hs,row,ep,mesh,run,flat)
        cfg.agents[0].sensor_specifications = [s for s in specs if s.uuid=='rgb']+[depth]
        cfg.sim_cfg.create_renderer = cfg.sim_cfg.requires_textures = True
        cfg.sim_cfg.load_semantic_mesh = False
        cfg.sim_cfg.gpu_device_id = 0
        self.np, self.mn, self.rot = np, mn, quaternion.as_rotation_matrix
        x,y,z,w = ep['start_rotation']
        initial = self.rot(np.quaternion(w,x,y,z))
        self.basis = np.column_stack((-initial[:,2], -initial[:,0], initial[:,1]))
        self.height = float(cam['position'][1])
        self.engine = hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
        try:
            self.agent = self.engine.get_agent(0)
            state = self.agent.get_state()
            state.position, state.rotation, state.sensor_states = ep['start_position'],ep['start_rotation'],{}
            self.agent.set_state(state,True)
            self.origin = self.agent.get_state().position.astype(float)
            for a in actions:
                self.act(a)
            rgb,(xyh,_,_),yaw,pitch = self.observe()
            rgb_sha = _sha(str((rgb.dtype.str,rgb[None].shape)).encode()+rgb.tobytes())
            recorded = pre[t]['pre']['rgb']
            delta = math.dist(xyh[:2],logged['xy'])
            heading = abs((yaw-logged['yaw']+180.)%360.-180.)
            tilt_error = abs(pitch-logged['pitch'])
            valid = rgb_sha==recorded and delta<.001 and heading<.01 and tilt_error<.01
            audit = dict(uid=uid, trigger_t=t, shard_sha256=ds, episode_sha256=ident['episode_sha256'],
                         prefix_actions_sha256=_sha(bytes(actions)), version=hs.__version__,
                         rgb_sha256=rgb_sha, expected_rgb_sha256=recorded, rgb_exact=rgb_sha==recorded,
                         valid=valid, position_error_m=delta, yaw_error_deg=heading, pitch_error_deg=tilt_error,
                         camera=dp, forward_m=run['forward_m'], turn_deg=run['turn_deg'],
                         allow_sliding=run['allow_sliding'], gpu=os.getenv('CUDA_VISIBLE_DEVICES'),
                         sensors=['rgb','depth'], odometry='ideal episode FLU, heading and optical pitch in degrees',
                         source_sha256=_sha(Path(__file__).read_bytes()))
            with dest.open('x') as f:
                json.dump(audit,f,indent=2,allow_nan=False)
            if not valid:
                raise ValueError('Replay sensor or pose mismatch, see sim.json')
        except BaseException:
            self.close()
            raise

    def observe(self):
        np = self.np
        state = self.agent.get_state()
        camera = state.sensor_states['rgb']
        # Only relative pose is available to the caller. Camera axes are right, down, forward.
        xyh = (state.position.astype(float)-self.origin) @ self.basis
        xyh[2] += self.height
        R = self.basis.T @ self.rot(camera.rotation) @ np.diag([1.,-1.,-1.])
        yaw = math.degrees(math.atan2(R[1,2],R[0,2]))
        pitch = math.degrees(math.asin(float(np.clip(R[2,2],-1.,1.))))
        obs = self.engine.get_sensor_observations()
        rgb = np.ascontiguousarray(obs['rgb'][:,:,:3],dtype=np.uint8)
        lo,hi = self.lo,self.hi
        norm = (np.clip(obs['depth'].reshape(480,640),lo,hi)-lo)/(hi-lo)
        z = np.where((norm>0)&(norm<1),lo+norm*(hi-lo),np.where(norm>=1,hi,lo)).astype(np.float32)
        return rgb,(xyh,R,z),yaw,pitch

    def act(self, action):
        if action in (1,2,3):
            return bool(self.agent.act(int(action)))
        if action not in self.tilt:
            raise ValueError('Expected a move, turn, or camera tilt')
        mn = self.mn
        rotation = mn.Quaternion.rotation(mn.Deg(self.tilt[action]),mn.Vector3.x_axis())
        for sensor in self.agent._sensors.values():
            sensor.node.rotation = sensor.node.rotation * rotation
        return False

    def close(self):
        if self.engine is not None:
            self.engine.close()
            self.engine = None
