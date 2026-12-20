"""Read-only scoring of completed branches. Instance annotations enter only here."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from ch4_assoc_env import load,save,check,digest
import json
import ch4_assoc


def read(f):
    return list(map(json.loads,f.read_bytes().splitlines()))


def audit(a):
    root=a.experiment
    frames=root/'rebuild02'
    camera_meta=load(a.offline/'results.json')['branches']
    c=load(root/'reselect02/certificate.json')
    evidence=np.load(root/'reselect02/evidence.npz')
    calls=load(root/'reselect02/receipts.json')
    def frame(t,i):
        k=f't{t}'
        with np.load(frames/(k+'.npz')) as r:
            f=dict({name:r[name] for name in ('pose','axes','depth','f')},mask=r['masks'][i])
            sensor=r['rgb'][None]
            import hashlib
            h=hashlib.sha256(str((sensor.dtype.str,sensor.shape)).encode()+sensor.tobytes()).hexdigest()
            check(h==camera_meta[k]['rgb_hash'],'misaligned ground truth')
        archive=a.offline/'offline_instances'/(k+'.npz')
        check(digest(archive)==camera_meta[k]['instance_archive_sha256'],'labels altered')
        labels=np.load(archive)['labels']
        return f,labels[f['mask']]
    def counts(ids):
        return dict(Counter(map(str,ids)))
    tracks=[]
    total={}
    diagnostics={}
    for key,tag,past,index in [('old','negative',c['neg_t'],c['negative']),('new','positive',c['pos_t'],c['positive'])]:
        i,=[r['index'] for r in calls if r['t']==past and r['vote']=='yes']
        u,x=frame(past,i)
        v,y=frame(c['t'],index)
        views={'src':u,'dst':v}
        pv=np.vstack([ch4_assoc.photo_cloud(f)[0] for f in views.values()])
        check(np.allclose(pv,evidence[key],rtol=0,atol=1e-10),'wrong source mask')
        total[key]=(pv,np.r_[x,y])
        sweeps={}
        for tau in (.04,.08,.12):
            r,_=ch4_assoc.evaluate(views,tau=tau)
            sweeps[str(tau)]=dict(status=r['status'],agreement=[d['agreement'] for d in r['details'].values()])
        tracks.append(dict(name=tag,time=[past,c['t']],indices=[i,index],pixels=[counts(x),counts(y)],sensitivity=sweeps))
        diagnostics[key]=views
    opposite={}
    for name,key in [('old','new'),('new','old')]:
        z,_=ch4_assoc.evaluate(dict(a=diagnostics[name]['src'],b=diagnostics[key]['dst']))
        opposite[name]=dict(status=z['status'],hit_voxels=[v['matched_voxels'] for v in z['details'].values()])
    all_results={}
    for folder in a.arms:
        d=root/folder
        result=load(d/'result.json')
        dec=[x for x in read(d/'decisions.jsonl') if x['kind']=='decision']
        line=read(d/'motion.jsonl')
        check(result['branch_actions']==[x['action'] for x in dec],'control alignment')
        check(line[-1]['over']==result['over'],'termination')
        xy=np.asarray([v['goal'] for v in dec])
        if result['arm'].startswith('native_'):
            from ch4_online_reconcile_audit import semantic_support,rows
            check(a.reference and a.online,'native arms require matched handback runs')
            stamp=result['prefix']
            check(digest(a.online/'active'/f'switch_{stamp}.npz')==load(d/'settings.json')['snapshot_sha'],'snapshot')
            base,trial=[rows(r/'prefix.jsonl') for r in (a.reference,a.online)]
            check(base[stamp]['pre']==trial[stamp]['pre'],'fork')
            frames=sorted({c[k] for k in ('neg_t','pos_t','t')})
            chosen=np.load(d/'selected.npz')['cloud']
            goals={str(x['t']):x['goal'] for i,x in enumerate(dec)
                   if i==0 or np.linalg.norm(xy[i]-xy[i-1])>.001}
            tags=semantic_support(base,trial,a.offline,frames,chosen,goals)
            check(max(x['distance'] for x in tags['goals'].values())<1e-7,'untraceable point')
            valid=[x['t']+1 for x in line if x['t']+1>=stamp and not x['over'] and x['after']['distance_to_goal']<.1]
            all_results[folder]=dict(metrics=result['metrics'],total_actions=result['steps'],
                path_m=result['path_m'],first_valid_pose=min(valid,default=None),eligible_steps=len(valid),
                action_sha=result['actions_sha'],tags=tags,hit=result['branch_hits'],stop=result['called_stop'],
                min_rho=min(x['rho'] for x in dec),aborted=not result['over'])
            continue
        factual=result['arm']=='keep'
        p,labels=total['old' if factual else 'new']
        if not factual and (d/'selected.npz').exists():
            chosen=np.load(d/'selected.npz')['cloud']
            dist,ix=cKDTree(p).query(chosen)
            check(dist.max()<1e-8,'unknown geometry')
            p,labels=chosen,labels[ix]
        dist,ix=cKDTree(p[:,:2]).query(xy)
        check(dist.max()<(.01 if factual else 1e-7),'untraceable point')
        ids=labels[ix]
        changes=[[v['t'],int(ids[i])] for i,v in enumerate(dec) if i==0 or ids[i]!=ids[i-1]]
        valid=[x['t']+1 for x in line if x['t']+1>=result['prefix'] and not x['over'] and x['after']['distance_to_goal']<.1]
        all_results[folder]=dict(metrics=result['metrics'],aborted=not result['over'],stop=result['called_stop'],
            prefix=result['prefix'],total_actions=result['steps'],path_m=result['path_m'],additional_m=result['branch_m'],
            hit=result['branch_hits'],first_valid_pose=min(valid,default=None),eligible_steps=len(valid),
            nearest_label=counts(ids),changes=changes,source=counts(labels),max_match_error_m=float(max(dist)),
            point_changes=int((np.linalg.norm(np.diff(xy,axis=0),axis=1)>.001).sum()),action_sha=result['actions_sha'])
    save(a.out,dict(tracks=tracks,cross=opposite,results=all_results))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('experiment','offline','out'):
        p.add_argument(key,type=Path)
    p.add_argument('arms',nargs='+')
    p.add_argument('--reference',type=Path)
    p.add_argument('--online',type=Path)
    audit(p.parse_args())
