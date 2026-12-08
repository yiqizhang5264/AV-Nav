"""Audit original panel-02 masks against a CPU replay of the actual episode actions."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
from itertools import islice

import cv2
import habitat_sim as hs
import numpy as np


def masks(path):
    image = cv2.imread(str(path))
    if image is None or image.shape[0] != 1000 or image.shape[1] < 2333:
        raise ValueError(path)
    panel = image[:, 1333:2333]
    b, g, r = cv2.split(panel)
    green = (b < 65) & (g > 190) & (r < 65)
    gray = (np.max(panel, axis=2) < 155) & ((np.max(panel, axis=2) - np.min(panel, axis=2)) < 14)
    return green, gray, panel


def iou(a, b):
    count = int(np.sum(a | b))
    return round(float(np.sum(a & b)) / max(1, count), 6)


def main(root, out):
    sys.path[:0] = [str(root/'scripts'), str(root/'diagnostics/room_search_20261208')]
    import probe_action_geometry as geometry
    import probe_habitat_motion as motion
    from replay_full_opportunities import run_config
    from audit_route_camera import policy_xy

    with (root/'data/episode_master_index.csv').open() as stream:
        index = list(csv.DictReader(stream))
    row, = [r for r in index if r['episode_uid'] == 'qyAac8rV8Zk:90']
    actions = geometry.read_actions(row)
    run, flat, cfg_info = run_config(Path(row['provenance_path']).with_name('stderr.log'))
    ep, mesh, _, groups, dataset_sha = geometry.episode_geometry(row, run)
    cfg, _ = motion.create_config(hs, row, ep, mesh, run, flat)
    assert not cfg.sim_cfg.create_renderer and not cfg.agents[0].sensor_specifications
    with hs.Simulator(cfg) as engine:
        poses = motion.run_motion(engine, ep, actions)
        distance = geometry.distance_query(hs, engine.pathfinder, np.concatenate([g[2] for g in groups]))
        error_m = abs(distance(poses[-1]) - json.loads(row['metrics_json'])['distance_to_goal'])
    assert error_m < .005
    imdir = Path(row['image_dir']); out.mkdir(parents=True,exist_ok=False)
    modes = []
    with Path(row['stdout_path']).open() as stream:
        off = int(row['stdout_start_line'])
        for n, line in enumerate(islice(stream,off-1,int(row['stdout_end_line'])),off):
            m = re.search(r'Step: (\d+) \| Mode: (\w+) \| Action: (\d+)',line)
            if m:
                assert len(modes) == int(m[1]) and actions[len(modes)] == int(m[3]); modes.append((m[2],n))
    selected = (0,168,169,170,171,199,200,201,202,203,204,215,216,238,239,240,241,251,252,253,291,292,293,294,305,313,314,315,316,317,328,329,330,331,341,342,468,483,499)
    latest = None; kept = {}; records=[]; img_rows=[]
    pxy=np.array([policy_xy(ep,p) for p in poses]); xy_px=(500-20*pxy).astype(np.int32)[:,::-1]; path_mask = np.zeros((1000,1000),np.uint8)
    for t, act in enumerate(actions):
        if t:
            cv2.line(path_mask,tuple(xy_px[t-1]),tuple(xy_px[t]),255,13)
        else:
            cv2.circle(path_mask,tuple(xy_px[t]),6,255,-1)
        if t not in selected:
            continue
        green,gray,panel=masks(imdir/f'{t}.jpg');kept[t]=(green,gray)
        records.append(dict(t=t,action=act,mode=modes[t][0],stdout_line=modes[t][1],world_xyz=poses[t].tolist(),
                            xy=pxy[t].tolist(),green_pixels=int(green.sum()),dark_gray_pixels=int(gray.sum()),
                            green_far_from_actual_prefix=int(np.logical_and(green,path_mask==0).sum())))
        if t in (201,202,203,239,240,241,292,293,330):
            ys,xs=np.where(green | gray)
            img_rows.append((t,panel))
    selected_pairs=[(201,202),(202,203),(201,203),(203,239),(239,240),(240,241),(241,292),(292,293),(201,293),(239,293),(329,330),(201,330),(239,330),(292,330),(293,330)]
    pairs=[dict(ts=[a,b],green_iou=iou(kept[a][0],kept[b][0]),gray_iou=iou(kept[a][1],kept[b][1])) for a,b in selected_pairs]
    # Compare the allegedly new trajectory to the same worker's *earlier episodes*. Use only phases where
    # a fresh noninitial floor map can be rendered. The earliest and latest images offer negative controls.
    history=[]; target=kept[203][0]
    for prior in index:
        folder=Path(prior['image_dir'])
        if folder.parent!=imdir.parent or int(folder.name)>=int(imdir.name):continue
        if not float(json.loads(prior['metrics_json']).get('traveled_stairs',0)):
            continue
        count=int(prior['image_frame_count']); times=set([0,count-1]);src=Path(prior['stdout_path'])
        with src.open() as f:
            last=None
            for l in islice(f,int(prior['stdout_start_line'])-1,int(prior['stdout_end_line'])):
                m=re.search(r'Step: (\d+) \| Mode: (\w+)',l)
                if not m:continue
                t=int(m[1]);mode=m[2]
                if mode!=last and mode in ('initialize','climb_stair_initialize','look_up_back','look_down_back') and t>12:
                    times.update(x for x in (t-1,t,t+1,t+2) if x<count)
                last=mode
        for stamp in sorted(times):
            green,_,_=masks(folder/f'{stamp}.jpg')
            shared=int((green & target).sum())
            history.append(dict(uid=prior['episode_uid'],run_index=int(folder.name),t=stamp,green_pixels=int(green.sum()),
                                green_iou=iou(target,green),overlap=shared))
    history.sort(key=lambda a:-a['green_iou'])
    body=dict(uid=row['episode_uid'],source_image_dir=str(imdir),source_log=row['stdout_path'],dataset_sha256=dataset_sha,config=cfg_info,
              target=row['target_category'],metrics=json.loads(row['metrics_json']),native_distance_error=error_m,
              world_height_range=[float(poses[:,1].min()),float(poses[:,1].max())],records=records,pairs=pairs,
              preceding_images_compared=len(history),preceding_episodes_compared=len(set(r['uid'] for r in history)),
              best_preceding_green_matches=history[:15],xy_step_max=float(np.linalg.norm(np.diff(poses[:,[0,2]],axis=0),axis=1).max()))
    (out/'result.json').write_text(json.dumps(body,indent=2))
    canvas=np.full((930,990,3),250,np.uint8)
    for i,(t,panel) in enumerate(img_rows):
        x=(i%3)*330;y=(i//3)*310
        cv2.putText(canvas,f't{t}: {modes[t][0]}',(x+2,y+21),cv2.FONT_HERSHEY_SIMPLEX,.58,(33,33,33),1,cv2.LINE_AA)
        canvas[y+27:y+307,x:x+325]=cv2.resize(panel[220:780,170:820],(325,280),interpolation=cv2.INTER_AREA)
    assert cv2.imwrite(str(out/'map02.jpg'),canvas)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    args=p.parse_args(); cv2.setNumThreads(1); main(args.root.resolve(),args.out.resolve())
