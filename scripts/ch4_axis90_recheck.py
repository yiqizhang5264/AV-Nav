"""Freeze the actions up to each exposure/semantic update for independent scoring."""
from pathlib import Path
import json,sys
from PIL import Image
import numpy as np
from ch4_oa_audit import YAW
from ch4_view_route import turn

def recheck(folder,out,evaldir=None):
    events=[json.loads(v) for v in (folder/'active/events.jsonl').read_bytes().splitlines()]
    report=json.loads((folder/'report.json').read_bytes())
    t=events[0]['t']
    times=sorted({e['t'] for e in events if e['event'] in ['exposure','axis_observation','end_probe']})
    assert [e['action']for e in events if e['event']=='executed']==report['actions']
    if evaldir is None:
        with out.open('x') as f:json.dump(dict(t=t,branches={f't{i}':report['actions'][:i-t] for i in times}),f)
        return
    info=json.loads((evaldir/'results.json').read_bytes())
    rows=[]
    for i in times:
        key=f't{i}'
        x=info['branches'][key]
        assert x['exposure_t']==i and x['actions']==report['actions'][:i-t]
        rgb=np.asarray(Image.open(evaldir/(key+'.png')))
        row=dict(t=i,target_pixels=x['target_pixels'],sides=x['side_bands_clear'],edge=x['touches_edge'])
        for v in events:
            if v['t']!=i:continue
            if v['event']=='exposure':
                assert np.array_equal(rgb,np.asarray(Image.open(folder/'active'/(v['name']+'.png'))))
                row.update(slot=v['slot'],check=v['check']['valid'],png_verified=True)
            elif v['event']=='axis_observation':
                a,b,c,h=v['box']
                pic=np.asarray(Image.open(folder/'active'/('oa_%04d_%02d.png'%(i,v['index']))))
                assert np.array_equal(rgb[b:h,a:c],pic)
                row.update(box=v['box'],yaw=v['yaw'],reference_error=abs(turn(v['yaw']-YAW)) if v['yaw'] is not None else None,
                           accepted=v['accepted'],crop_verified=True)
        rows.append(row)
    with out.open('x') as fp:json.dump(rows,fp,indent=1,allow_nan=False)
    print('Checked',len(rows),'frames')
if __name__=='__main__':recheck(*map(Path,sys.argv[1:]))
