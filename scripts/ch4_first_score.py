"""Post-hoc only. Audit all frozen first-view branches. Inputs may never enter a policy."""
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from ch4_oa_audit import YAW

def read(path):
    return json.loads(path.read_bytes())

def score(plans,results,masks,predictions):
    candidates=read(plans)
    run=read(results)
    assert hashlib.sha256(plans.read_bytes()).hexdigest()==run['candidates_sha256']
    frames=read(predictions)['frames']
    assert len(candidates)==len(run['branches'])==len(frames)-1
    rows=[]
    for i,v in enumerate(candidates):
        key=f'pose_{i:03d}'
        sensor=run['branches'][key]
        assert v['actions']==sensor['actions']
        mask=np.unpackbits(np.load(masks/(key+'.npy'))).reshape(480,640)
        assert mask.sum()==sensor['target_pixels']
        det=frames[key]['couch']
        # Commit to the highest detector score before looking at the label mask.
        obs=max(det,key=lambda a:a['score']) if det else {}
        hits=0
        area=0
        if obs:
            a,b,c,d=obs['box']
            hits=int(mask[b:d,a:c].sum())
            area=(c-a)*(d-b)
        recall=hits/max(1,int(mask.sum()))
        err=abs((obs['yaw']-YAW+180)%360-180) if hits and obs.get('yaw') is not None else None
        ok=sensor['motion_exact'] and sensor['side_bands_clear']
        rows.append(dict(id=i,actions=len(v['actions']),score=v['score'],complement_per_action=v['complement_per_action'],
                    path=sensor['path_m'],moved=sensor['motion_exact'],bands=sensor['side_bands_clear'],
                    collided=bool(sensor['collisions_zero_based']),at_edge=sensor['touches_edge'],
                    pixels=int(mask.sum()),new=sensor['new_target_voxels_5cm'],det_count=len(det),
                    confidence=obs.get('score'),mask_recall=recall,purity=hits/max(area,1),err=err,
                    useful=bool(ok and recall>=.5 and err is not None and err<=30)))
    return rows

def report(rows):
    modes={}
    for k in ('score','complement_per_action'):
        order=sorted(rows,key=lambda x:-x[k])
        print(k,'Spearman for #new',round(float(spearmanr([x[k] for x in rows],[x['new'] for x in rows])[0]),3))
        for n in [1,5,10,20,len(order)]:
            a=order[:n]
            print(n,'new median',float(np.median([r['new'] for r in a])),
                  'flags', {k:sum(x[k] for x in a) for k in ('moved','bands','collided','at_edge','useful')})
        print('top10',[x['id'] for x in order[:10]])
        modes[k]=order
    a,b=modes.values()
    print('top10 shared',len(set(x['id'] for x in a[:10])&set(x['id'] for x in b[:10])))
    print('useful ids',[x['id'] for x in rows if x['useful']])
    print('top',a[0])
    print('detected',sum(bool(x['det_count'])for x in rows),'top box touches',sum(x['mask_recall']>0 for x in rows))
    print('ranked same-budget differences')
    for n in sorted(set(x['actions']for x in rows)):
        i,j=(next(x for x in seq if x['actions']==n)for seq in (a,b))
        if i['id']!=j['id']:print(n,[(x['id'],x['useful'],x['new']) for x in (i,j)])

if __name__=='__main__':
    p,r,m,f,out=map(Path,sys.argv[1:])
    rows=score(p,r,m,f)
    report(rows)
    with out.open('x',newline='',encoding='utf-8-sig') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
