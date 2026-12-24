"""Post-terminal station inspection. Never imported by the live policy.

RUN REBUILD OUT STEP SLOT --measured-pose --local-floor --ray-regions
The station is frozen before assigning semantic labels or querying NavMesh.
"""
from collections import Counter, defaultdict
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import ch4_visibility_audit as audit
from ch4_assoc_env import check, save, digest
import ch4_live_signal as sig
import ch4_sector_live as live
import ch4_local_sector as loc


def inspect(source, rebuild, out, t, slot):
    _, ctx = audit.capture(audit.run,source,rebuild,out,t,True)
    ev, g, plan, info = (ctx[k] for k in ('ev','g','plan','new'))
    target = g['surface']
    at = np.array(plan.goals['ABC'.index(slot)].xy)
    shot = info['shots'][slot]
    cells = set(map(tuple,info['landing_cells']))
    nearby = [loc.G*(np.array(c)-loc.route.O) for c in cells
              if np.linalg.norm(loc.G*(np.array(c)-loc.route.O)-at)<.25+.036]
    tr = ctx['tr']['t']
    trigger = next(e['info'] for e in ev if e['t']==tr and e['event']=='signal')
    linked = dict(trigger['candidates'][trigger['index']]['associated_boxes'])
    linked[tr] = trigger['index']
    linked.update({e['t']:e['info']['index'] for e in ev if tr<e['t']<=t and e['event']=='update'})
    recorded = next(e['info']['points'] for e in ev if e['event']=='update' and e['t']==t)
    samples,proxy = loc._Volume(g,ctx['start']).support(g)
    check(not proxy,'measured instance support required')
    samples = np.vstack(samples)
    provenance=defaultdict(list)
    masks={}
    # Keep original floating coordinates, never round points to a nearby object.
    for k,j in linked.items():
        cam=ctx['cameras'][k]
        mask=sig._surface(cam.frame,cam.boxes[j])
        masks[k]=mask
        for p,(y,x) in zip(sig._points(cam.frame,mask),np.argwhere(mask)):
            provenance[tuple(p)].append((k,int(y),int(x)))
    check(all(tuple(p) in provenance for p in target), 'source coordinates')
    # All ground truth enters strictly after the original plan.
    import ch4_occlusion_replay as rp
    import quaternion
    rp.setup(source)
    try:
        state=rp.agent.get_state()
        p0,q0=state.position.astype(float).copy(),state.rotation.normalized()
        rot=quaternion.as_rotation_matrix(q0)
        labels={}
        for k in range(t+1):
            if k in linked:
                rec,_,_,lab,_=rp.frame(k)
                check(rec['rgb'] and rec['depth'], 'bad replay '+str(k))
                labels[k]=lab.copy()
            if k<t:rp.act(rp.actions[k])
        pf=rp.eng.pathfinder
        def name(s):
            return rp.table.get(int(s),{}).get('category','unknown')
        def hist(ids):
            return {str(j):[name(j),int(n)] for j,n in Counter(map(int,ids)).most_common()}
        def semantic(p):
            ids={int(labels[k][y,x]) for k,y,x in provenance[tuple(p)]}
            return next(iter(ids)) if len(ids)==1 else -1
        tagged=np.array([semantic(p) for p in target])
        is_target=np.isin(tagged,rp.targets)
        sink=np.array([name(s)=='sink' for s in tagged])
        origin=dict(recorded=recorded,reconstructed=len(target),unique_steps=sorted(linked),
            duplicates=sum(len(provenance[tuple(p)])>1 for p in target),
            ambiguous=int((tagged==-1).sum()),labels=hist(tagged),targets=rp.targets,
            target_count=int(is_target.sum()),sink_count=int(sink.sum()),
            ray_targets=hist([semantic(p) for p in samples]),
            per_mask={str(k):hist(labels[k][masks[k]]) for k in sorted(linked)})
        def world(xy):
            p=p0+rot@np.array([-xy[1],0.,-xy[0]])
            p[1]=rec['xyz'][1]
            return p
        def local(p):
            a=rot.T@(np.asarray(p)-p0)
            return np.array([-a[2],-a[0]])
        check(np.linalg.norm(world(ctx['start'])-rec['xyz'])<.001,'pose')
        def nav(xy):
            xyz=world(xy)
            s=pf.snap_point(xyz)
            path=rp.hs.ShortestPath()
            path.requested_start=np.array(rec['xyz'],np.float32)
            path.requested_end=s
            found=pf.find_path(path)
            offset=np.linalg.norm((xyz-s)[[0,2]])
            return dict(xy=xy,navigable=bool(pf.is_navigable(xyz)),snap_xy=local(s),
                offset_m=float(offset),vertical_shift_m=float(s[1]-xyz[1]),
                snapped_path_m=float(path.geodesic_distance) if found else None,
                snap_inside_plan=loc.route.cell(local(s)) in cells)
        def render(tag,xy,yaw,pitch):
            state=rp.agent.get_state()
            state.position=world(xy)
            state.rotation=q0*quaternion.from_rotation_vector([0,np.radians(yaw),0])
            state.sensor_states={}
            rp.agent.set_state(state,True)
            for _ in range(round(abs(pitch)/30)):
                rp.act(4 if pitch>0 else 5)
            actual,im,raw,lab,_=rp.frame(None,False)
            y,a=np.radians([yaw,pitch])
            c,s,cp,sp=np.cos(y),np.sin(y),np.cos(a),np.sin(a)
            axes=np.array([[s,c*sp,c*cp],[-c,s*sp,s*cp],[0,-cp,sp]])
            depth=np.where(raw<=.5,0.,np.minimum(raw,5.))
            frame=(np.r_[xy,g['height']],axes,depth)
            checks={key:live.check_shot(frame,pts,g['focal']) for key,pts in
                    [('all',target),('exclude_sink',target[~sink]),('target_only',target[is_target])] if len(pts)}
            vis=audit.frame_stats(lab,rp.targets)
            u,v=np.meshgrid((np.arange(640)-319.5)/g['focal'],(np.arange(480)-239.5)/g['focal'])
            h=loc.BODY_H+depth*(axes[2,0]*u+axes[2,1]*v+axes[2,2])
            near=(depth>=.5)&(np.abs(h)>.05)&(np.abs(depth*u)<.6)
            near[:,32:608]=False
            check(int(near.sum())==sum(s['near'] for s in checks['all']['sides']), 'side check')
            xyz=(np.stack((u,v,np.ones_like(u)),axis=2)[near]*depth[near,None])@axes.T
            distances=np.linalg.norm(xyz[:,:2],axis=1)
            details=dict(near=hist(lab[near]),side_overlap_target=int(np.isin(lab[near],rp.targets).sum()),
                         min_near_ground_range_m=float(distances.min()) if len(distances) else None)
            Image.fromarray(im).save(out/(tag+'.png'))
            return dict(tag=tag,xy=xy,yaw=float(yaw),pitch=float(pitch),nav=nav(xy),
                        projection=loc.tg.frame(g,xy,yaw,pitch),views=vis,checks=checks,**details)
        base=nav(at)
        snap=base['snap_xy']
        rows=[render('C_nominal',at,shot['yaw'],shot['pitch']),
              render('snap_fixed',snap,shot['yaw'],shot['pitch'])]
        aim=loc.aim(g,snap)
        if aim and (aim['yaw'],aim['pitch'])!=(shot['yaw'],shot['pitch']):
            rows.append(render('snap_reaim',snap,aim['yaw'],aim['pitch']))
        for yaw in range(-180,180,30):
            for pitch in (-60,-30,0,30,60):
                if not loc.tg.frame(g,snap,yaw,pitch):continue
                if any(z['yaw']==yaw and z['pitch']==pitch for z in rows[1:]):continue
                rows.append(render('snap_%d_%d'%(yaw,pitch),snap,yaw,pitch))
        data=dict(step=t,slot=slot,script=digest(__file__),events=digest(source/'active/events.jsonl'),
                  points=origin,adjacent=[nav(x) for x in nearby],snap_aim=aim,renders=rows)
        save(out/'station.json',data)
        print('points',{k:v for k,v in origin.items() if k!='per_mask'})
        print('nav',base,'aim',aim)
        for r in rows:
            print(r['tag'],r['views'],r['near'],r['min_near_ground_range_m'],r['checks']['all'])
    finally:
        if rp.eng is not None:rp.eng.close()


if __name__=='__main__':
    inspect(*(Path(p).resolve() for p in sys.argv[1:4]),int(sys.argv[4]),sys.argv[5])
