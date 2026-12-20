"""Audit how a room-colour exclusion would intersect archived bed navigation.
Read once at entry into the terminal continuous navigation run. Do not infer the
actual room/object class or the outcome under intervention from panel colours.
"""
import argparse
import sys
import math
import json
import gzip
import csv
from pathlib import Path
from collections import Counter
import subprocess
from ch4_terminal_sensitivity import read,save


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("live_run",type=Path)
    p.add_argument("dst",type=Path)
    a=p.parse_args()
    a.dst.mkdir(parents=True)
    rt=read(a.root/"experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json")
    sys.path[:]=[str(a.root/"checkout/beliefmapnav_failure_research/scripts"),*filter(None,rt['paths'])]
    import cv2
    import numpy as np
    import habitat_sim as hs
    import probe_action_geometry as geo
    import replay_full_opportunities as rp
    cv2.setNumThreads(1)
    palette=cv2.applyColorMap(np.linspace(0,255,10,dtype=np.uint8).reshape(-1,1),cv2.COLORMAP_JET).reshape(10,3)
    labels=['living','office','dining','bathroom','stairs','storage','kitchen','bedroom','toilet','corridor']
    def location(panel,xy,radius):
        row,col=(500-20*np.asarray(xy)).astype(int)
        dr,dc=np.mgrid[-radius:radius+1,-radius:radius+1]
        keep=(dr**2+dc**2<=radius**2)
        y,x=dr[keep]+row,dc[keep]+col
        ok=(y>=0)&(y<1000)&(x>=0)&(x<1000)
        pix=panel[y[ok],x[ok]].astype(float)
        dist=np.linalg.norm(pix[:,None]-palette,axis=2)
        counts=np.bincount(dist[dist.min(axis=1)<45].argmin(axis=1),minlength=10)
        k=int(counts.argmax())
        return dict(col=int(col),row=int(row),counts=counts.tolist(),total=int(counts.sum()),
                    majority=labels[k] if counts.sum()>=50 and counts[k]*2>counts.sum() else 'unresolved')
    def read_map(path):
        img=cv2.imread(str(path))
        assert img is not None
        if img.shape[:2]!=(1000,7733):return None
        return img[:,-1200:-200]
    def collect(img,coords):
        if img is None:return None
        return {k:{str(rad):location(img,xy,rad) for rad in [10,20,30]} for k,xy in coords.items()}
    live={}
    for e in map(json.loads,open(a.live_run/'active/events.jsonl')):
        if e['event']!='trigger':continue
        t=e['t']
        path=a.live_run/f'merge_images/1/{t}.jpg'
        live[t]=collect(read_map(path) if path.is_file() else None,{'aim':e['geometry']['center']})
    save(a.dst/'triggers.json',dict(label_order=labels,live=live))
    idx={r['episode_uid']:r for r in csv.DictReader(open(a.root/'data/episode_master_index.csv')) if r['target_category']=='bed'}
    with gzip.open(a.root/'diagnostics/module_events_02/timeline.jsonl.gz')as f:
        archive={r['episode_uid']:r['rows'] for r in map(json.loads,f) if r['episode_uid'] in idx}
    assert set(archive)==set(idx)
    engines=rp.EngineCache(hs)
    results=[]
    summary={}
    try:
        for uid in sorted(idx):
            row=idx[uid]
            hist=archive[uid]
            success=int(row['success'])
            rec=dict(uid=uid,success=success,eligible=False)
            results.append(rec)
            if hist[-1]['mode']!='navigate' or hist[-1]['action']!=0:continue
            assert len(hist)==int(row['image_frame_count']) and row['image_contiguous_from_zero']=='True'
            i=len(hist)-1
            while i and hist[i-1]['mode']=='navigate':i-=1
            d={e['event']:e.get('value') for e in hist[i]['events']}
            theta,rho=d['origin_theta_rad'],d['goal_xy_m']
            run, flat, meta=rp.run_config(Path(row["provenance_path"]).with_name("stderr.log"))
            ep,mesh,_,groups,_=geo.episode_geometry(row,run)
            engine=engines.get(row,ep,mesh,run,flat,meta['extracted_block_sha256'])
            assert max(rp.check_start(engine,ep))<1e-5
            actions=[e['action'] for e in hist[:i]]
            poses,dist=rp.measure_motion(hs,engine,actions,np.vstack([g[2]for g in groups]))
            assert abs(dist[-1]-hist[i]['distance_m'])<1e-4
            q=engine.get_agent(0).get_state().rotation
            y0=2*math.atan2(ep['start_rotation'][1],ep['start_rotation'][3])
            yaw=2*math.atan2(q.y,q.w)-y0
            dx,_,dz=poses[-1]-np.array(ep["start_position"])
            xy=np.array([-math.sin(y0)*dx-math.cos(y0)*dz,-math.cos(y0)*dx+math.sin(y0)*dz])
            aim=xy+rho*np.array([math.cos(theta+yaw),math.sin(theta+yaw)])
            path=Path(row['image_dir'])/f'{i}.jpg'
            panel=collect(read_map(path),dict(aim=aim,agent=xy))
            rec.update(t=i,eligible=True,xy=xy.tolist(),aim=aim.tolist(),image=str(path),readout=panel)
    finally:engines.close()
    for outcome in [0,1]:
        cases=[x for x in results if x['success']==outcome and x['eligible']]
        summary[outcome]=dict(n=sum(x['success']==outcome for x in results),eligible=len(cases),
            counts={f'{k}_{r}':Counter(x['readout'][k][str(r)]['majority'] if x['readout'] else 'missing'
                for x in cases)for k in ['agent','aim'] for r in [10,20,30]})
    save(a.dst/'cohort.json',dict(summary=summary,cases=results,argv=sys.argv,
        revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),labels=labels))
    print(summary)


if __name__=='__main__':main()

