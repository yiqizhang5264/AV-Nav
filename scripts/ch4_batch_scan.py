"""Prospective trigger audit on a recorded prefix. No semantic image, distance or label for decisions."""
import argparse, gzip, hashlib, json, os, random, subprocess, sys, tempfile, time, traceback
from pathlib import Path
from collections import deque

NAMES={'plant':'potted plant','tv_monitor':'tv','sofa':'couch'}
def usable_pixel_box(box):
    """Detector coordinates have already been rounded to native image pixels."""
    x,y,r,b=box
    return 0<=x and r<=640 and 0<=y and b<=480 and r-x>=2 and b-y>=2

def reasons(score,box,events):
    x,y,r,b=box
    return [k for k,v in [('below_policy',score<.8),('boundary',min(x,y,640-r,480-b)<=1),
             ('unresolved_cloud','map_post_false' in events)] if v]

def write(path,doc):
    with path.open('x') as f:json.dump(doc,f,indent=1,allow_nan=False,default=lambda a:a.tolist())
def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path); p.add_argument('out',type=Path)
    p.add_argument('--shard',type=int,required=True);p.add_argument('--n',type=int,required=True)
    p.add_argument('--limit',type=int)
    p.add_argument('--only',nargs='+')
    p.add_argument('--cloud-miss',action='store_true',
                   help='Additional audit: only fire at native map_post_false on the current policy step')
    p.add_argument('--boundary-only',action='store_true',
                   help='Only consider boxes within 1 px of a sensor edge. No confidence-only trigger.')
    a=p.parse_args()
    a.out=a.out.resolve()
    a.out.mkdir(exist_ok=False,parents=True)
    w=a.root/'experiments/aa_wave1_20261203_01'
    meta=json.loads((w/'services/yolov7.json').read_bytes())
    weight=Path(meta['weight'])
    samweight=Path(json.loads((w/'services/sam.json').read_bytes())['weight'])
    paths=json.loads((w/'arms/ep83_A0/historical_runtime.json').read_bytes())['paths']
    sys.path[:]=[str(a.root/'checkout/beliefmapnav_failure_research/scripts'),str(weight.parents[1]),*filter(None,paths)]
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    import cv2,numpy as np,torch,habitat_sim as hs
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from replay_full_opportunities import check_start,run_config
    from restore_native_sensor_snapshot import apply
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    cv2.setNumThreads(1)
    scratch=tempfile.TemporaryDirectory(dir=a.out)
    (Path(scratch.name)/'yolov7').symlink_to((Path(meta['cwd'])/'yolov7').resolve(),target_is_directory=True)
    os.chdir(scratch.name)
    from vlfm.vlm import yolov7,sam
    from vlfm.vlm.server_wrapper import str_to_image,image_to_str
    assert geo.checksum(weight)=='b370120a414bf32b5d65fc808e5a32c8d9b3c63902d1bc41894fc9d86eccf9cb'
    assert geo.checksum(samweight)=='6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f'
    assert geo.checksum(Path(yolov7.__file__))==meta['module_sha256']
    assert geo.checksum(Path(sam.__file__))==json.loads((w/'services/sam.json').read_bytes())['module_sha256']
    # This loader lowercases its path when testing for a local checkpoint.
    assert Path(str(weight.resolve()).lower()).samefile(weight)
    yolo=yolov7.YOLOv7(str(weight.resolve()))
    seg=sam.MobileSAM(str(samweight))
    ids=json.loads((a.root/'named_review_20261207/semantic/ids.json').read_bytes())
    master={r['episode_uid']:r for r in geo.read_csv(a.root/'data/episode_master_index.csv')}
    assert len(ids)==len(set(ids))==92
    chosen=ids[a.shard::a.n][:a.limit]
    if a.only: chosen=[i for i in chosen if i in a.only]
    with gzip.open(a.root/'diagnostics/module_events_02/timeline.jsonl.gz','rt') as f:
        data={q['episode_uid']:q['rows'] for q in map(json.loads,f) if q['episode_uid'] in chosen}
    def miss(row):
        return any(e['event']=='map_post_false' for e in row['events'])
    if a.cloud_miss:
        # Only avoid rendering negative episodes. Timing within each episode remains causal.
        by_id={u:[r['policy_step'] for r in data[u] if miss(r)] for u in chosen}
        write(a.out/'event_universe.json',by_id)
        chosen=[u for u in chosen if by_id[u]]
    write(a.out/'provenance.json',dict(argv=sys.argv,commit=commit,seed=0,ids=chosen,models={str(x):geo.checksum(x) for x in
      [weight,samweight,Path(yolov7.__file__),Path(sam.__file__),Path(__file__)]},torch=torch.__version__,habitat=hs.__version__,
      cuda=os.environ['CUDA_VISIBLE_DEVICES'],card=torch.cuda.get_device_name(),jpeg=90,min_box_px=[2,2]))
    def run_one(uid,i):
        start=time.monotonic()
        row=master[uid]; rows=data[uid]
        target=NAMES.get(row['target_category'],row['target_category'])
        commands=[r['action'] for r in rows]
        assert all(t==r['policy_step'] for t,r in enumerate(rows)) and 0 not in commands[:-1]
        run,flat,conf=run_config(Path(row['provenance_path']).with_name('stderr.log'))
        ep,mesh,_,_,ds=geo.episode_geometry(row,run)
        cfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
        specs,cam,tilt=sem.camera_and_actions(hs,flat)
        dep=hs.CameraSensorSpec()
        dep.uuid,dep.sensor_type,dep.sensor_subtype='depth',hs.SensorType.DEPTH,hs.SensorSubType.PINHOLE
        dep.resolution,dep.position,dep.orientation,dep.hfov=[480,640],cam['position'],cam['orientation'],79
        assert cam['hfov']==79 and cam['height']==480 and cam['width']==640
        cfg.agents[0].sensor_specifications=[specs[0],dep]
        cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=True
        cfg.sim_cfg.load_semantic_mesh=False
        cfg.sim_cfg.gpu_device_id=0
        eng=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
        try:
            assert max(check_start(eng,ep))<1e-5
            agent=eng.get_agent(0)
            dst=a.out/('%03d'%i)
            dst.mkdir()
            record=dict(uid=uid,target=target,index=i,status='no_trigger',n=0,n_target_frames=0,n_proposals=0,
                 baseline_actions=len(commands),fork=None,dataset_hash=ds,action_hash=hashlib.sha256(bytes(commands)).hexdigest(),
                 config=conf,events=[],min_box_px=[2,2],n_skipped=0)
            cache={};poses=deque(maxlen=2)
            for t,r in enumerate(rows):
                st=agent.get_state()
                c=st.sensor_states['rgb']
                eligible=r['mode'] in ('explore','navigate') and abs(c.rotation.x)<.0005 and abs(c.rotation.z)<.0005
                if eligible and a.cloud_miss and not miss(r):
                    # Maintain the identical two-observation RGB buffer even when the
                    # native check does not warrant a detector call on this frame.
                    img=eng.get_sensor_observations()['rgb'][:,:,:3]
                    poses.append((t,np.ascontiguousarray(img)))
                elif eligible:
                    obs=eng.get_sensor_observations()
                    rgb=np.ascontiguousarray(obs['rgb'][:,:,:3])
                    h=digest(rgb)
                    if h not in cache:
                        pic=str_to_image(image_to_str(rgb,quality=90))
                        raw=yolo.predict(pic).to_json()
                        cache[h]=sorted([(float(s),[float(x) for x in np.rint(np.array(b)*[640,480,640,480])])
                                 for b,s,tag in zip(raw['boxes'],raw['logits'],raw['phrases']) if tag==target],reverse=True)
                    record['n']+=1
                    if cache[h]:
                        record['n_target_frames']+=1
                        for score,box in cache[h]:
                            if not usable_pixel_box(box):
                                record['events'].append(dict(t=t,mode=r['mode'],score=score,box=box,
                                    why=[],skip='out_of_bounds_or_under_2px'))
                                record['n_skipped']+=1
                                continue
                            why=reasons(score,box,[e['event'] for e in r['events']])
                            step=dict(t=t,mode=r['mode'],score=score,box=box,why=why)
                            record['events'].append(step)
                            if not why or (a.boundary_only and 'boundary' not in why):continue
                            record['n_proposals']+=1
                            mask=seg.segment_bbox(str_to_image(image_to_str(rgb,quality=90)),box)>0
                            z=obs['depth']
                            valid=mask&(z>=.5)&(z<5)&np.isfinite(z)
                            step.update(pixels=int(mask.sum()),valid=int(valid.sum()))
                            if valid.sum()<24:continue
                            if a.cloud_miss:assert 'unresolved_cloud' in why
                            record.update(status='trigger',fork=t)
                            (dst/'views').mkdir();(dst/'perception').mkdir()
                            rgb0=poses[0][1] if poses else rgb
                            for name,img in [('current',rgb),('history',rgb0)]:
                                assert cv2.imwrite(str(dst/'views'/(name+'.png')),img[:,:,::-1])
                            assert cv2.imwrite(str(dst/'perception/mask.png'),mask.astype('uint8')*255)
                            np.savez_compressed(dst/'views/current.npz',depth=z)
                            write(dst/'input.json',dict(uid=uid,target=target,raw_category=row['target_category'],fork=t,
                                score=score,box_xyxy=box,history_t=poses[0][0] if poses else t,why=why,world_position=st.position,
                                camera_position=c.position,camera_wxyz=sem.q_wxyz(c.rotation),rgb_sha256=h,depth_sha256=digest(z),
                                mask_sha256=geo.checksum(dst/'perception/mask.png'),action_hash=record['action_hash'],dataset_hash=ds))
                            break
                        if record['fork'] is not None:break
                    poses.append((t,rgb))
                if r['action']==0:break
                apply(agent,r['action'],tilt)
            record.update(seconds=time.monotonic()-start,unique_rgb=len(cache))
            write(dst/'scan.json',record)
            print(i,uid,target,record['status'],record['fork'],record['n'],round(record['seconds'],1),flush=True)
        finally:eng.close()
    for uid in chosen:
        try:run_one(uid,ids.index(uid))
        except Exception:
            write(a.out/('%03d_error.json'%ids.index(uid)),dict(uid=uid,error=traceback.format_exc()))
            traceback.print_exc()
            if a.limit:raise
    os.chdir(a.out)
    scratch.cleanup()

if __name__=='__main__':main()
