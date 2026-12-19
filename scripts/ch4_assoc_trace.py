"""Trace legacy tracker rejections on a frozen stable_route replay.

Run ch4_assoc_trace.py PROBE CAPTURE NEW_OUT. Read the original detector boxes,
actions and committed planning envelopes, regenerate every MobileSAM mask and
point write, and verify all recorded writes and captured station observations.
No label, semantic sensor, Qwen or navigation policy is used for association.
"""
import json
from pathlib import Path
import random
import sys
import numpy as np
from ch4_assoc_capture import Replay, read, sha
from ch4_first_plan import restore
import ch4_live_signal as signal
from ch4_sector_live import check_shot


def explain(g, cloud, frame, boxes, save=None):
    c, axes, z = signal._coordinates(frame)
    q = (cloud-c) @ axes
    u = np.floor(320+signal.F*q[:, 0]/np.maximum(q[:, 2], .01)).astype(int)
    v = np.floor(240+signal.F*q[:, 1]/np.maximum(q[:, 2], .01)).astype(int)
    ok = (q[:, 2]>.5)&(q[:, 2]<5.)&(u>=0)&(u<640)&(v>=0)&(v<480)
    inside = int(ok.sum())
    ok[ok] = abs(z[v[ok],u[ok]]-q[ok,2])<=.08
    u, v = u[ok], v[ok]
    if save is not None:
        np.savez_compressed(save, u=u, v=v, residual=q[ok,2]-z[v,u])
    result = dict(previous_points=len(cloud), in_frame=inside, depth_seeds=len(u),
                  unique_seed_pixels=len(np.unique(v*640+u)), candidates=[])
    for b in boxes:
        mask = signal._surface(frame,b)
        row = dict(surface=mask is not None, raw_pixels=int(b['mask'].sum()))
        result['candidates'].append(row)
        if mask is None:
            continue
        row.update(mask_pixels=int(mask.sum()), seed_hits=int(mask[v,u].sum()),
                   recall=float(mask[v,u].mean()) if len(u) else None)
        bounded = signal._bounded(g,signal._points(frame,mask))
        row['bounded'] = len(bounded)
        if len(bounded)<24:
            continue
        pts = signal._reduced(np.vstack((cloud,bounded)))
        projected = np.c_[pts[:,:2]@g['tangent'],pts[:,:2]@g['front'],pts[:,2]]
        lo,hi = np.quantile(projected,[.005,.995],axis=0)
        limit = 1.25*np.asarray(g['prior']['intervals'])[:,2]
        row.update(trial_points=len(pts), trial_extent_m=(hi-lo).tolist(),
                   limit_m=limit.tolist(), axes_exceeded=[
                       a for a,x in zip(('tangent','front','up'),hi-lo>limit) if x])
    return result


def trace(probe,cap,out):
    report = read(probe/'report.json')
    assert report['mode']=='stable_route'
    root,episode,archive = map(Path,report['cmd'][1:4])
    raw = (probe/'active/events.jsonl').read_bytes()
    events = [json.loads(s) for s in raw.splitlines()]
    assert report['actions']==[e['action'] for e in events if e['event']=='executed']
    obs = {e['t']:e for e in events if e['event']=='obs'}
    logged = {e['t']:e for e in events if e['event']=='update'}
    committed = {e['t']:e['geometry'] for e in events if e['event']=='envelope' and e['geometry']}
    exposures = {e['t']:e for e in events if e['event']=='exposure'}
    capture = read(cap/'capture.json')
    stations = {capture['views'][s]['t']:s for s in 'ABC'}
    assert capture['actions_sha']==sha(bytes(report['actions']))
    g,_,_,_,_,trigger,prefix = restore(episode,archive)
    assert report['prefix_sha']==prefix['archive_sha256']
    cloud = g.pop('surface')
    start = trigger['t']
    assert set(obs)==set(range(start+1,start+1+len(report['actions'])))
    w = root/'experiments/aa_wave1_20261203_01'
    meta = read(w/'services/sam.json')
    paths = read(w/'arms/ep83_A0/historical_runtime.json')['paths']
    weight = Path(meta['weight'])
    sys.path[:] = [str(Path(__file__).resolve().parent),
                   str(root/'checkout/beliefmapnav_failure_research/scripts'),
                   str(weight.parents[1]),*filter(None,paths)]
    import cv2,torch
    import probe_action_geometry as geo
    from vlfm.vlm import sam
    from vlfm.vlm.server_wrapper import str_to_image,image_to_str
    assert geo.checksum(weight)==report['stamps'][str(weight)]==capture['sam_sha256']
    assert geo.checksum(Path(sam.__file__))==meta['module_sha256']
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    cv2.setNumThreads(1)
    out.mkdir(parents=True,exist_ok=False)
    seg = sam.MobileSAM(str(weight))
    sim = Replay(root,episode,start,out)
    stable = False
    rows = []
    try:
        for n,action in enumerate(report['actions']):
            t = start+n+1
            assert bool(sim.act(action))==((t-1) in report['collisions']),t
            event = obs[t]
            assert event['phase']=='trip'
            if not event['boxes']:
                assert t not in logged and t not in committed and t not in stations
                continue
            rgb,frame,yaw,pitch = sim.observe()
            assert np.allclose([*frame[0][:2],yaw,pitch],[*event['xy'],event['yaw'],event['pitch']],atol=1.e-4),t
            im = str_to_image(image_to_str(rgb,quality=90))
            boxes = [dict(box=b,score=s,mask=seg.segment_bbox(im.copy(),b)>0) for b,s in event['boxes']]
            archive=out/('seeds_'+stations[t]+'.npz') if t in stations else None
            row = dict(t=t,station=stations.get(t),**explain(g,cloud,frame,boxes,archive))
            new,pts,info = signal.update(g,cloud,frame,rgb,boxes)
            row['legacy'] = info
            assert row['depth_seeds']==info['n_projected']
            assert info['matched']==(t in logged),(t,info,logged.get(t))
            if t in logged:
                ref = logged[t]
                for key,val in ref['info'].items():
                    assert np.allclose(val,info[key],rtol=0,atol=1.e-7),(t,key,val,info[key])
                for key,val in ref['geometry'].items():
                    assert np.allclose(val,new[key],rtol=0,atol=1.e-7),(t,key,val,new[key])
                cloud = pts
                if not stable:
                    g = new
            if t in committed:
                assert t in logged
                stable = True
                g = dict(g,**committed[t])
                for key in ['center','front','tangent']:
                    g[key] = np.asarray(g[key])
            if t in stations:
                with np.load(cap/(stations[t]+'.npz')) as saved:
                    for key,val in zip(('rgb','pose','axes','depth'),(rgb,*frame)):
                        assert np.array_equal(saved[key],val),(t,key)
                    assert len(boxes)==1 and np.array_equal(saved['raw_mask'],boxes[0]['mask'].squeeze()),t
                    assert np.array_equal(saved['mask'],signal._surface(frame,boxes[0])),t
                check = check_shot(frame,cloud,signal.F)
                for key in ('supported','bands','in_frame'):
                    assert np.allclose(check[key],exposures[t]['check'][key],rtol=0,atol=1.e-7),(t,key)
                row['exposure'] = check
                print(json.dumps(row),flush=True)
            rows.append(row)
    finally:
        sim.close()
    result = dict(probe=str(probe),capture=str(cap),commit=report['commit'],log_sha256=sha(raw),
                  prefix_sha=report['prefix_sha'],sam_sha256=capture['sam_sha256'],
                  actions_sha=capture['actions_sha'],verified_updates=len(logged),
                  verified_stations=stations,commits_t=sorted(committed),rows=rows)
    (out/'trace.json').write_text(json.dumps(result,indent=2))
    print('Verified writes',len(logged),'station times',stations,flush=True)


if __name__=='__main__':
    trace(*(Path(s).resolve() for s in sys.argv[1:]))
