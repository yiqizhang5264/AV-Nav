"""Offline audit after all decisions, never imported by control or model code."""
from pathlib import Path
import json,math,sys
from PIL import Image
import numpy as np
from ch4_assoc_env import save,load,sha,check


def audit_surfaces(folder,artifact,branch,target,last):
    with np.load(folder/'stop_inputs.npz') as s,np.load(artifact/'offline_instances/final.npz') as gt:
        labels=gt['labels']
        raw=gt['depth']
        depth=s['depth']
        valid=(raw>.5)&(raw<5)
        check(np.allclose(depth[valid],raw[valid],atol=.0001),'stop depth')
        counts={}
        for name,k in [('historical','legacy'),('shared','shared')]:
            q=(s[name]-s['pose'])@s['axes']
            z=q[:,2]
            u=np.floor(320+float(s['f'])*q[:,0]/np.maximum(z,.01)).astype(int)
            v=np.floor(240+float(s['f'])*q[:,1]/np.maximum(z,.01)).astype(int)
            inside=(u>=0)&(u<640)&(v>=0)&(v<480)&(z>=.5)&(z<5.)
            d=depth[v.clip(0,479),u.clip(0,639)]
            support=inside&(d>=.5)&(d<5)&(np.abs(d-z)<=.08)
            check(support.sum()==last[k]['pixels_supported'],'terminal support')
            indices=np.unique(640*v[support]+u[support])
            values=labels.ravel()[indices]
            ids,n=np.unique(values,return_counts=True)
            counts[name]=dict(supported_points=int(support.sum()),unique_pixels=len(indices),
                same_instance=int((values==target).sum()),
                histogram=[(int(i),branch['visible_categories'][str(i)],int(c)) for i,c in zip(ids,n)])
        return counts


def audit(folder,artifact):
    res=load(folder/'result.json')
    events=[json.loads(v) for v in (folder/'active/events.jsonl').read_bytes().splitlines()]
    motion=[json.loads(v) for v in (folder/'motion.jsonl').read_bytes().splitlines()]
    f=res['fork']
    h=res['verified_at']
    a=res['actions']
    check(len(motion)==len(a)==res['steps'] and sha(bytes(a))==res['actions_sha'],'log mismatch')
    check(all(r['t']==t and r['action']==a[t] for t,r in enumerate(motion)),'missing actions')
    executed=[v for v in events if v['event']=='executed']
    check([(v['t'],v['action']) for v in executed]==list(enumerate(a[f:],f)),'reconstructed actions')
    check(len(a)-f<=res['review_budget'] and len(a)<=500,'deadline')
    def fetch(name):return [v for v in events if v['event']==name]
    stopped=res['called_stop']
    check(stopped==(a[-1]==0) and 0 not in a[:-1],'STOP')
    if h is None:h=len(a)
    if stopped:
        check(res['over'] and res['authorized'] and len(fetch('stop_approved'))==1,'authorization')
        check(fetch('association')[-1]['evidence']['status']=='linked','geometry')
        check(fetch('review')[-1]['verdict']=='positive','category')
        check(fetch('semantic_request')[-1]['request_sha']==load(folder/'qwen.json')['request_sha'],'binding')
        req=fetch('review_request')[-1]
        check(all(v['round_id']==res['rounds'] and v['t']<=h for v in req['views']),'stale photo')
        for v in req['views']:
            with Image.open(folder/'active'/(v['name']+'.png')) as im:
                check(sha(im.tobytes())==v['rgb_sha256'],'RGB hash')
        last=fetch('stand_check')[-1]
        check(last['t']==len(a)-1 and last['shared']['valid'] and last['legacy']['valid'],'STOP safety')
        check(all(v['legacy']['approved_offset']<=.036 for v in fetch('stand_check')),'standability')
        check(bool(res['metrics']['success'])==(res['metrics']['distance_to_goal']<.1),'task success')
        s=res['start']['distance_to_goal']
        check(abs(res['metrics']['spl']-res['metrics']['success']*s/max(s,res['path_m']))<1e-5,'SPL')
    elif res['reason'].startswith('association_'):
        check(not (fetch('semantic_request') or fetch('stand_check') or fetch('stop_approved')
              or res['authorized'] or len(a)>h),'rejected association advanced')
    summary={k:res[k] for k in ['reason','uid','metrics','path_m','steps','collisions','fork','verified_at','authorized']}
    summary.update(segment_sha=sha(bytes(a[f:h])),trip_steps=h-f,approach=a[h:],
             pre_m=motion[f-1]['path_m'],review_m=motion[h-1]['path_m']-motion[f-1]['path_m'],
             approach_m=res['path_m']-motion[h-1]['path_m'],
             at_verification=motion[h-1]['after'],dock_checks=fetch('stand_check'),
             pointnav_in_dock=[v for v in fetch('pointnav') if v['phase']=='dock'],
             pointnav_in_trip=sum(v['phase']=='trip' for v in fetch('pointnav')),
             episodes_end=res['over'])
    if artifact is None:
        save(folder/'checked.json',summary)
        if stopped:save(folder/'branches.json',dict(t=f,branches={'final':a[f:-1]}))
    else:
        eva=load(artifact/'results.json')
        b=eva['branches']['final']
        check(stopped and b['actions']==a[f:-1] and b['exposure_t']==len(a)-1,'audit sequence')
        with Image.open(folder/'stop.png') as im,Image.open(artifact/b['image']) as rendered:
            check(im.tobytes()==rendered.tobytes(),'stop view')
        check(math.dist(fetch('stand_check')[-1]['xy'],b['actual']['xy'])<.001,'position')
        check(abs(res['path_m']-summary['pre_m']-b['path_m'])<1.e-4,'route length')
        summary.update(final_rgb_exact=True,semantic_id=eva['instance'],visible_pixels=b['target_pixels'],
                       target_edges=b['edge_pixels_LRTB'],target_bbox=b['bbox_xyxy_inclusive'])
        summary['support_audit']=audit_surfaces(folder,artifact,b,eva['instance'],last)
        save(artifact/'terminal.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('dock_checks','pointnav_in_dock')}))


if __name__=='__main__':audit(Path(sys.argv[1]),None if len(sys.argv)==2 else Path(sys.argv[2]))
