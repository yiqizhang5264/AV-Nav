"""First-view probe from a saved trigger plus hash-checked observations. No future frames."""
from pathlib import Path
import time, sys, json, subprocess
import numpy as np
from PIL import Image
from scipy import ndimage
import ch4_first_view as first
import ch4_live_signal as signal


def read(p):
    return json.loads(p.read_bytes())


def mask(folder):
    current,ann=[np.asarray(Image.open(folder/name)) for name in ['current.png','annotation.png']]
    border=np.any(ann!=current,axis=2)
    assert np.all(ann[border]==[255,0,255])
    lab,n=ndimage.label(ndimage.binary_fill_holes(border)&~border)
    assert n
    inner=1+np.argmax(np.bincount(lab.ravel())[1:])
    m=border|(lab==inner)
    assert np.array_equal(m&~ndimage.binary_erosion(m),border)
    assert m.sum()==read(folder/'measurement.json')['mask_pixels']
    return m


def restore(ep,folder):
    audit=read(folder/'audit.json')
    assert audit['valid']
    t=audit['trigger']
    with np.load(folder/'frames.npz') as f:
        frames=list(zip(f['xyh'],f['R'],f['z']))
    assert len(frames)==t+1
    obs={}
    with (ep/'active/events.jsonl').open() as events:
        for e in map(json.loads,events):
            if e['event']=='obs':obs[e['t']]=e
            if e['event']=='trigger':
                trigger=e
                break
    assert trigger['t']==t and obs[t]['pitch']==0
    def path(s,k):return ep/'active/signal'/f't{s:04d}_box{k:02d}'
    prior=read(path(*trigger['lineage'][-1])/'geometry.json')
    g=dict(prior)
    for k in ['center','front','tangent']:g[k]=np.array(g[k])
    samples=[]
    poses=[]
    for s,k in trigger['lineage']:
        assert s<=t
        p=signal._points(frames[s],mask(path(s,k)))
        if s==t:p=signal._bounded(g,p)
        samples.append(signal._reduced(p))
        poses.append(frames[s][0])
    points=samples[-1]
    for old in samples[:-1]:
        points=signal._reduced(np.vstack((points,signal._bounded(g,old))))
    assert len(points)==trigger['points'],(len(points),trigger['points'])
    g['surface']=points
    start=frames[-1][0][:2]
    category=read(ep/'identity.json')['category']
    return g,frames,obs,poses,category,trigger,audit


def main(ep,folder,out):
    g,frames,obs,poses,category,trigger,audit=restore(ep,folder)
    t=trigger['t']
    start=frames[-1][0][:2]
    points=g['surface']
    stamp=time.perf_counter()
    chosen,info,rows=first.plan(g,frames,start,obs[t]['yaw'],poses,category)
    info.update(seconds=time.perf_counter()-stamp,raw_points=len(points),trigger=t,
                category=category,command=sys.argv,sensor_archive=audit['archive_sha256'],
                commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    controls={}
    # Choose the turn from the image edge, not the tangent coordinate system.
    x,y,r,b=obs[t]['boxes'][trigger['lineage'][-1][1]][0]
    controls['turn_to_cut']=[2 if x<640-r else 3]
    if chosen is not None:controls['proposed']=chosen['actions']
    if rows:
        controls['cheapest']=min(rows,key=lambda v:(len(v['actions']),-v['margin']))['actions']
        controls['complement']=max(rows,key=lambda v:v['complement_per_action'])['actions']
    out.mkdir(exist_ok=False)
    def write(name,data):
        with (out/name).open('x') as f:json.dump(data,f,indent=1,allow_nan=False)
    write('candidates.json',rows)
    write('audit.json',dict(info,chosen=chosen))
    write('plans.json',dict(t=t,branches=controls))
    print(json.dumps(dict(info,chosen=chosen,branches=controls),indent=1))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
