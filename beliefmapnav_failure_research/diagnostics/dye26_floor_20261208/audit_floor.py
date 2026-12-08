"""Audit original floor-panel transitions against native body motion in DYehNKdT76V:26."""
import argparse
from collections import Counter
import csv
import hashlib
from itertools import islice
import json
from pathlib import Path
import re
import sys

import cv2
import habitat_sim as hs
import numpy as np


def mask(panel, name):
    b, g, r = cv2.split(panel.astype(np.int16))
    if name == 'gray':
        return (np.maximum.reduce([b,g,r]) - np.minimum.reduce([b,g,r]) <= 16) & (np.maximum.reduce([b,g,r]) <= 131)
    if name == 'path':
        return (g >= 154) & (g-b >= 100) & (g-r >= 100)
    if name == 'explored':
        return (np.abs(b-200) <= 10) & (g >= 245) & (np.abs(r-200) <= 10)
    raise ValueError(name)


def inspect(root, output):
    sys.path[:0] = [str(root/'scripts'), str(root/'diagnostics/room_search_20261208')]
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    from replay_full_opportunities import run_config
    from audit_route_camera import policy_xy

    master = root/'data/episode_master_index.csv'
    with master.open() as stream:
        row, = [r for r in csv.DictReader(stream) if r['episode_uid']=='DYehNKdT76V:26']
    log = Path(row['stdout_path'])
    first = int(row['stdout_start_line'])
    with log.open() as stream:
        lines = list(enumerate(islice(stream,first-1,int(row['stdout_end_line'])),first))
    acts, progress = [], []
    for lineno, line in lines:
        event = re.search(r'Step: (\d+) \| Mode: (\w+) \| Action: (\d+)',line)
        if event:
            t, mode, cmd=event.groups()
            assert int(t)==len(acts)
            acts.append(dict(t=int(t),mode=mode,act=int(cmd),line=lineno))
        change=re.search(r'Climb Stair -- Distance Change: ([\d.e+-]+) and Stick Step (\d+)',line)
        if change:
            progress.append(dict(t=len(acts),distance_delta=float(change[1]),counter_before=int(change[2]),line=lineno))
    commands=geo.read_actions(row)
    assert [a['act'] for a in acts]==commands
    run,flat,_=run_config(Path(row['provenance_path']).with_name('stderr.log'))
    ep,mesh,_,groups,dataset_sha=geo.episode_geometry(row,run)
    cfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
    assert not cfg.sim_cfg.create_renderer
    with hs.Simulator(cfg) as engine:
        poses=motion.run_motion(engine,ep,commands)
        goal_dist=geo.distance_query(hs,engine.pathfinder,np.concatenate([g[2] for g in groups]))
        terminal_error=abs(goal_dist(poses[-1])-json.loads(row['metrics_json'])['distance_to_goal'])
        goal_dists=[float(goal_dist(p)) for p in poses]
    assert terminal_error<0.005
    xy=np.array([policy_xy(ep,p) for p in poses]); pixels=(-xy*20+500).astype('int32')[:,::-1].copy()
    path_full=np.zeros((1000,1000),np.uint8); path_floor=np.zeros_like(path_full)
    images=Path(row['image_dir']); summary=[]; masks_old=None; visual={}
    panels_to_save=(203,204,265,266,267,277,278,279,290)
    for t,a in enumerate(acts):
        if t and not np.array_equal(pixels[t-1],pixels[t]):
            cv2.line(path_full,tuple(pixels[t-1]),tuple(pixels[t]),255,3)
            if t>=268:
                cv2.line(path_floor,tuple(pixels[t-1]),tuple(pixels[t]),255,3)
        if t not in set(panels_to_save) and not 262<=t<=290:
            continue
        file=images/f'{t}.jpg';frame=cv2.imread(str(file)); assert frame is not None and frame.shape[0]==1000
        panel=frame[:,1333:2333]; masks={k:mask(panel,k) for k in ('gray','explored','path')}
        p=masks['path']; green_xy=np.argwhere(p)
        # Admit a further five pixels around the 3-pixel native line to tolerate JPEG, rounding and agent painting.
        near=cv2.dilate(path_full,np.ones((11,11),np.uint8))>0
        here=path_floor.copy();cv2.circle(here,tuple(pixels[t]),2,255,-1)
        near_floor=cv2.dilate(here,np.ones((11,11),np.uint8))>0
        body=poses[t]; disp=poses[t+1]-body
        result=dict(**a,xyz=body.tolist(),xy_policy=xy[t].tolist(),next_xyz=poses[t+1].tolist(),
                    translation_m=float(np.linalg.norm(disp)),goal_distance_m=goal_dists[t],
                    gray=int(masks['gray'].sum()),explored=int(masks['explored'].sum()),green=int(p.sum()),
                    green_outside_episode=int((p&~near).sum()),green_outside_since_267=int((p&~near_floor).sum()),
                    green_bounds_row_col=[green_xy.min(axis=0).tolist(),green_xy.max(axis=0).tolist()] if len(green_xy) else [],
                    sha256=hashlib.sha256(file.read_bytes()).hexdigest())
        if masks_old and masks_old[0]+1==t:
            for name,m in masks.items():
                old=masks_old[1][name]; union=int((old|m).sum())
                result[name+'_iou_with_previous']=float((old&m).sum()/union) if union else None
        masks_old=(t,masks); summary.append(result)
        if t in panels_to_save:
            visual[t]=panel[220:675,335:710].copy()
    output.mkdir(parents=True,exist_ok=False)
    rows=[]
    for times in ((203,204,265),(266,267,277),(278,279,290)):
        tiles=[]
        for t in times:
            im=cv2.copyMakeBorder(visual[t],36,0,0,0,cv2.BORDER_CONSTANT,value=(255,255,255));cv2.putText(im,f't{t}   {acts[t]["mode"]}',(6,25),cv2.FONT_HERSHEY_SIMPLEX,0.62,(15,15,15),1,cv2.LINE_AA);tiles.append(im)
        rows.append(np.hstack(tiles))
    assert cv2.imwrite(str(output/'original_panels.jpg'),np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,93])
    s=poses[204:267]; horizontal=np.linalg.norm(np.diff(poses[:,[0,2]],axis=0),axis=1)
    summary_file=dict(uid=row['episode_uid'],source_image_dir=str(images),source_stdout=str(log),dataset_sha256=dataset_sha,
                      stdout_bounds=[first,int(row['stdout_end_line'])],native_error_m=terminal_error,
                      initial_y=float(poses[0,1]),elevation_range_m=np.ptp(poses[:,1]).item(),
                      climb_delta_y_204_to_266=float(s[-1,1]-s[0,1]),climb_range_y_204_to_266=np.ptp(s[:,1]).item(),
                      climb_horizontal_travel_m=float(horizontal[204:266].sum()),
                      last_30_climb_forward=sum(a['act']==1 for a in acts[236:266]),last_30_climb_travel_m=float(horizontal[236:266].sum()),
                      max_step_horizontal_m=float(horizontal.max()),final_metrics=json.loads(row['metrics_json']),
                      poses_cpu=poses.tolist(),modes=[a['mode'] for a in acts],progress=progress,panels=summary)
    (output/'result.json').write_text(json.dumps(summary_file,indent=1,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();inspect(a.root.resolve(),a.output.resolve())
