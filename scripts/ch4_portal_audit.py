"""Post-terminal portal diagnostic. Run with the recorded policy scripts first on PYTHONPATH.
Usage: python -m ch4_portal_audit RUN REBUILD VISIBILITY_JSON NEW_DIR
Does not change the run or load this module into an online controller.
"""
import sys, json, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import ch4_local_sector as l
from ch4_visibility_audit import capture
from ch4_assoc_env import save, load, check, digest


def audit(p,d,prior,out):
    out.mkdir(exist_ok=False)
    a=load(prior)
    t=a['t']
    check(digest(p/'active/events.jsonl')==a['source_sha']==load(d/'rebuild.json')['input_sha'],'run')
    events=[json.loads(r) for r in (p/'active/events.jsonl').read_bytes().splitlines()]
    obs=[e for e in events if e['event']=='obs']
    report=next(e['report'] for e in events if e['event']=='proposal' and e['t']==t)
    g=dict(a['g'])
    start=np.array(obs[t]['xy'])
    with np.load(d/f't{t}.npz') as v:g['focal']=float(v['f'])
    vol=l._Volume(g,start)
    keys=report['integrated_indices']
    for i in keys:
        with np.load(d/f't{i}.npz') as v:vol.integrate(v['pose'],v['axes'],v['depth'])
    rep={}
    trail=np.array([e['xy'] for e in obs[:t+1]])
    (grid,proposal),q=capture(vol.navigation,start,trail,rep)
    check(all(report[k]==v for k,v in rep.items()),'navigation counters')
    check(np.allclose(proposal,[v['xy'] for v in a['views']]),'candidate XY')
    split=q['split']
    goal=np.array(g['center'])
    def at(x):return tuple(np.rint((x-vol.origin[:2])/l.G).astype(int))
    def coords(ij):return vol.origin[:2]+l.G*ij
    eligible=np.argwhere(q['ok'])
    nearest=eligible[np.argmin(np.linalg.norm(eligible-vol.n,axis=1))]
    stop=at(obs[-1]['xy'])
    rid=int(split[stop])
    check(rid!=0 and obs[-1]['t']>t,'requires subsequent stop on a valid labelled cell')
    w=split==rid
    future=[]
    for e in obs[t:]:
        cell=at(e['xy'])
        future.append(dict(t=e['t'],xy=e['xy'],region=int(split[cell]),cut=bool(q['cuts'][cell])))
    def info(i):
        mask=(split==i)
        pos=coords(np.argwhere(mask))
        return dict(cells=int(mask.sum()),valid=int((mask&q['ok']).sum()),
                    floor_support=int((mask&q['floor']).sum()),profile=int((mask&q['profile']).sum()),
                    closest_m=float(np.min(np.linalg.norm(pos-goal,axis=1))))
    result=dict(policy=a['policy'],source=digest(l.__file__),script=digest(__file__),t=t,
                original=rep,center=goal,center_label=int(split[at(goal)]),center_body=bool(q['body'][at(goal)]),
                nearest=coords(nearest),distance=np.linalg.norm(coords(nearest)-goal),
                chosen=int(q['rid']),stop_region=rid,trajectory=future,proposal=proposal,
                before=l.ndi.label(q['road'])[1],regions={str(i):info(i) for i in range(1,rep['possible_rooms']+1)})
    np.savez_compressed(out/'map.npz',origin=vol.origin,G=l.G,**{k:q[k] for k in
        ['road','body','wall','floor','supported','profile','cuts','split','ok']})
    # Use semantic IDs only after exact recovery of all decisions and the local map.
    import ch4_occlusion_replay as rp
    rp.setup(p)
    rows=[]
    try:
        for i in range(t+1):
            if i in keys:
                rec,_,_,lab,_=rp.frame(i)
                check(rec['rgb'] and rec['depth'],'input hash')
                with np.load(d/f't{i}.npz') as data:
                    pose,rot,depth=data['pose'],data['axes'],data['depth']
                z=depth[2::4,2::4]
                valid=(z>.5)&(z<5.)
                pts=pose+(vol.rays@rot.astype(np.float32).T)[valid]*z[valid,None]
                ij=np.rint((pts[:,:2]-vol.origin[:2])/l.G).astype(int)
                ok=((ij>=0)&(ij<vol.shape[:2])).all(1)
                ok[ok]=w[tuple(ij[ok].T)]
                rows.append(np.c_[ij[ok],pts[ok,2]-vol.origin[2],lab[2::4,2::4][valid][ok]])
            if i<t:rp.act(rp.actions[i])
        returns=np.vstack(rows)
        def summarize(m):
            ret=returns[m]
            if not len(ret):return dict(samples=0)
            ids=Counter(map(int,ret[:,3]))
            return dict(samples=len(ret),cells=len(np.unique(ret[:,:2],axis=0)),
                z_quantiles=np.quantile(ret[:,2],[0,.5,1]),
                labels={str(s):[rp.table.get(s,{}).get('category','unknown'),c] for s,c in ids.items()})
        result['below']=summarize(returns[:,2]<-.035)
        result['within']=summarize(np.abs(returns[:,2])<=.035)
        result['above']=summarize(returns[:,2]>.035)
        result['nav_origin_y']=float(rp.ep['start_position'][1])
    finally:
        if rp.eng is not None:rp.eng.close()
    # Offline intervention only. Keep the recorded camera height, occupancy,
    # portal cuts, stance radius and frozen visibility samples unchanged.
    is_floor=np.array([rp.table.get(int(i),{}).get('category')=='floor' for i in returns[:,3]])
    cells=returns[is_floor,:2].astype(int)
    augmented=vol.floor.copy()
    augmented[tuple(cells.T)]=True
    new_support=(q['profile'] & l._within(augmented,l.RADIUS)) | l._within(vol.footsteps,l.G)
    supported=q['road'] & q['unblocked'] & new_support & ~q['cuts']
    candidates=np.argwhere(supported)
    nearest=candidates[np.argmin(np.linalg.norm(candidates-vol.n,axis=1))]
    chosen=int(split[tuple(nearest)])
    samples=np.asarray(a['samples']).reshape(2,-1,3)
    for k in ('center','front','tangent'):g[k]=np.asarray(g[k])
    def screen(mask):
        xy=coords(np.argwhere(mask))
        r=np.linalg.norm(xy-goal,axis=1)
        xy=xy[(r>.5)&(r<=l.LIMIT)]
        fit,yaw,pitch,_=l._framing(g,xy)
        groups=[vol.visibility(g,xy[fit][i:i+128],yaw[fit][i:i+128],pitch[fit][i:i+128],samples)
                for i in range(0,int(fit.sum()),128)]
        codes=np.concatenate(groups) if groups else np.empty(0,int)
        return dict(qualified=int(mask.sum()),in_range=len(xy),framed=int(fit.sum()),
                    reasons=dict(zip(('eligible','support_blocked','support_unknown','side_blocked','side_unknown'),
                                     np.bincount(codes,minlength=5).tolist())),eligible_xy=xy[fit][codes==0])
    before=screen(q['ok']&(split==result['chosen']))
    check(all(report[k]==v for k,v in before['reasons'].items()),'visibility counters')
    result.update(original_screen=before,offline_floor_only=dict(region=rid,marked_cells=len(np.unique(cells,axis=0)),
        real_floor_samples=len(cells),median_z=np.median(returns[is_floor,2]),
        chosen=chosen,new_nearest=coords(nearest),screen=screen(supported&(split==chosen))))
    save(out/'audit.json',result)
    print({k:v for k,v in result.items() if k not in ['trajectory','regions']})
    print([(r['t'],r['region'],r['cut']) for r in future])


if __name__=='__main__':
    audit(*(Path(s).resolve() for s in sys.argv[1:]))
