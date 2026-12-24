"""Post-terminal audit of a rejected proposal. No policy imports this file.

Input: ch4_guard_rebuild --all and the corresponding completed run.
Recompute the exact map and verification classes before using simulator
labels to check historical voxel sources and virtual camera views.
"""
import json, sys, hashlib
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import numpy as np
from PIL import Image
import ch4_local_sector as loc
import ch4_station_retry_probe as probe
from ch4_guard_check import Camera,geometry
from ch4_assoc_env import load,check,save,digest


def capture(fn, *args, **kwargs):
    """Read function locals at return without modifying any of the array operations."""
    result={}
    def record(frame,event,arg):
        if frame.f_code is fn.__code__ and event=='return':
            result.update(frame.f_locals)
    old=sys.getprofile()
    sys.setprofile(record)
    try:
        return fn(*args,**kwargs),result
    finally:
        sys.setprofile(old)


def trace(vol,camera,points,g):
    start=np.tile(camera,(len(points),1))
    (b,u),data=capture(vol.trace,start,points-start,g)
    collisions=data['check']&data['valid']&vol.hit[data['I']]
    idx=data['idx'][np.arange(len(points)),collisions.argmax(1)].copy()
    idx[~b]=-1
    return b,u,idx


def summary(v):
    return {str(i):int(n) for i,n in zip(*np.unique(v,return_counts=True))}


def frame_stats(lab,objects):
    rec={}
    for sid in objects:
        y,x=np.where(lab==sid)
        if len(x):
            rec[str(sid)]={'px':len(x),'bbox':[x.min(),y.min(),x.max()+1,y.max()+1]}
    return rec


def run(source,rebuild,out,t,compare=False):
    out.mkdir(exist_ok=False)
    events=source/'active/events.jsonl'
    doc=load(rebuild/'rebuild.json')
    check(doc['input_sha']==digest(events),'wrong rebuild')
    ev=list(map(json.loads,events.read_bytes().splitlines()))
    prop=next(e for e in ev if e['t']==t and e['event']=='proposal')
    tr=max((e for e in ev if e['t']<=t and e['event']=='trigger'),key=lambda e:e['t'])
    obs=next(e for e in ev if e['t']==t and e['event']=='obs')
    cameras=[Camera(rebuild/f't{k}.npz') for k in range(t+1)]
    c=SimpleNamespace(cameras=cameras)
    # Segmentation replay can have minor differences. Record EVERY drift; hard
    # checks below independently verify the logged final geometry and voxel map.
    offsets=[]
    old=probe.check
    def record_drift(ok,name):
        if not ok:
            if not name.startswith(('geometry ','cloud at ')):
                raise ValueError(name)
            state=sys._getframe(1).f_locals
            row=dict(t=state['i'],field=name)
            if name.startswith('geometry '):
                row['abs_max']=float(np.max(np.abs(np.array(state['g'][state['k']])-state['z'])))
            offsets.append(row)
    probe.check=record_drift
    try:
        updates=probe.reconstruct(source,ev,c,tr,t)
    finally:
        probe.check=old
    for k,value in prop['geometry'].items():
        check(np.allclose(c.g[k],value,rtol=0,atol=1e-7),'final geometry '+k)
    g=dict(geometry(prop['geometry']),surface=c.points,focal=cameras[t].f)
    frames=[cam.frame for cam in cameras]
    start=np.array(obs['xy'])
    args=(g,frames,start,load(source/'executed.json')['uid'],tr['track'],
          load(source/'identity.json')['category'],tr['rid'],t)
    _,_,info=loc.propose(*args)
    check(info==prop['report'],str(info))
    if compare:
        import ch4_axis90
        from ch4_sector_live import floor_route,check_shot
        from ch4_framing import clipped
        from dataclasses import asdict
        from time import perf_counter
        then=perf_counter()
        from ch4_region_cost import measured_view
        measured=None
        if '--measured-pose' in sys.argv and tr['t']<t:
            measured=measured_view(g,frames[-1],c.points,cameras[t].f,obs['yaw'],obs['pitch'],cameras[t].boxes)
        plan,free,new=loc.propose(*args,sector=ch4_axis90.select_window,regional=True,measured=measured,
                                  local_floor='--local-floor' in sys.argv,ray_regions='--ray-regions' in sys.argv)
        elapsed=perf_counter()-then
        order=None if plan is None else floor_route(free,start,plan)
        first_route=None
        if order:
            cells=set(map(tuple,new['landing_cells']))
            shot=new['shots'][order[0]]
            slot=plan.goals['ABC'.index(order[0])]
            def acceptable(x):
                if loc.route.cell(x) not in cells or loc.aim(g,x) is None:return False
                window=new['sector90']
                if window['mode']=='narrow':return True
                theta=np.degrees(np.arctan2(*(x-g['center'])[::-1]))
                return abs(loc.route.turn(theta-window['center']))<=45.+1e-8
            pts,cost,nodes=loc.route.lattice(free,start,obs['yaw'],slot.xy,shot['yaw'],
                                             tolerance=.24999,max_nodes=18000,terminal=acceptable)
            first_route=dict(waypoints=pts,discrete_cost=cost,nodes=nodes,
                             note='First route on the logged grid only. No PointNav or action execution.')
        live_proj=loc.tg.frame(g,start,obs['yaw'],obs['pitch'])
        reached=dict(estimated_view=loc.aim(g,start),actual_projection=live_proj,
                     clipped=clipped(cameras[t].boxes,live_proj),
                     measured=check_shot(frames[-1],c.points,cameras[t].f))
        result=dict(input_sha=digest(events),t=t,mask_delta=doc['mask_differences'],actual=reached,
                    update_deltas=offsets,old=info,new=new,elapsed_s=elapsed,order=order,
                    first_route=first_route,plan=None if plan is None else asdict(plan))
        save(out/'comparison.json',result)
        print(t,'eligible before/after',info.get('eligible',0),new.get('eligible',0),'order',order,
              new.get('selected'),new.get('regions'),flush=True)
        return
    keys,trail=loc._keys(frames,g['center'],g['height'])
    vol=loc._Volume(g,start)
    for i in keys:vol.integrate(*frames[i])
    (_,xy),region=capture(vol.navigation,start,trail,{})
    distance=np.linalg.norm(xy-g['center'],axis=1)
    xy=xy[(distance>.5)&(distance<=loc.LIMIT)]
    ok,yaw,pitch,_=loc._framing(g,xy)
    check(ok.all(),'framing discrepancy')
    (support,_),d=capture(vol.support,g)
    dense=d['p']
    samples=np.vstack(support)
    reasons,vis=capture(vol.visibility,g,xy,yaw,pitch,support)
    # Only remove the same-region gate for a screen-count diagnostic.
    alternatives=[]
    def stats(cells,keep=False):
        z=vol.origin[:2]+cells*loc.G
        dist=np.linalg.norm(z-g['center'],axis=1)
        z=z[(dist>.5)&(dist<=loc.LIMIT)]
        fit,ya,pi,_=loc._framing(g,z)
        a=vol.visibility(g,z[fit],ya[fit],pi[fit],support)
        if keep:
            for pos,y,p in zip(z[fit][a==0],ya[fit][a==0],pi[fit][a==0]):
                tile=tuple(np.rint((pos-vol.origin[:2])/loc.G).astype(int))
                alternatives.append(dict(id=len(alternatives)+1,xy=pos,yaw=y,pitch=p,
                    robot_dist_m=np.linalg.norm(pos-start),region=region['split'][tile]))
        return dict(in_range=len(z),framed=int(fit.sum()),reasons=summary(a),eligible=int((a==0).sum()))
    all_regions=stats(np.argwhere(region['ok']),True)
    here=region['here']
    here_id=region['split'][tuple(here)]
    same_as_robot=stats(np.argwhere(region['ok']&(region['split']==here_id))) if here_id else None
    hist={}
    views=[]
    for i,(pos,y,p) in enumerate(zip(xy,yaw,pitch)):
        cam=np.r_[pos,vol.h]
        hit,unknown,idx=trace(vol,cam,samples,g)
        bd,ud,idd=trace(vol,cam,dense,g)
        for cell in idx[hit]:
            hist[tuple(cell)]=Counter()
        views.append(dict(id=i+1,xy=pos,yaw=y,pitch=p,hit=hit,unknown=unknown,first=idx,
                         first_distance=np.linalg.norm(vol.origin+idx*loc.G-cam,axis=1),
                         lower=int(hit[:len(support[0])].sum()),upper=int(hit[len(support[0]):].sum()),
                         dense_hits=int(bd.sum()),side_hit=vis['side_hit'][i],side_unknown=vis['side_unknown'][i],
                         code=reasons[i]))
    cam=frames[-1][0]
    b,u,_=trace(vol,cam,samples,g)
    here_fit,here_y,here_p,_=loc._framing(g,start[None])
    here_codes,here_vis=capture(vol.visibility,g,start[None],here_y,here_p,support)
    actual_codes,actual_vis=capture(vol.visibility,g,start[None],np.array([obs['yaw']]),np.array([obs['pitch']]),support)
    data=dict(source=str(source),source_sha=digest(events),policy=doc['source_commit'],script=digest(__file__),
              t=t,updates=updates,verified_sensor_steps=doc['verified_sensor_steps'],
              mask_delta=doc['mask_differences'],update_deltas=offsets,proposal_equal=True,
              proposal=info,g=prop['geometry'],points=len(c.points),filtered=len(dense),samples=samples,
              views=views,alternatives=alternatives,actual_codes=actual_codes,actual_side_hit=actual_vis['side_hit'],
              span_m=float(np.linalg.norm(xy[:,None]-xy[None,:],axis=2).max()),
              selected_region=region.get('rid'),robot_region=here_id,
              robot_obs=obs,robot_fit=here_fit,robot_proposed_yaw=here_y,robot_proposed_pitch=here_p,
              robot_visibility=here_codes,robot_hit=b,robot_unknown=u,robot_side_hit=here_vis['side_hit'],
              robot_side_unknown=here_vis['side_unknown'],unrestricted=all_regions,robot_region_only=same_as_robot)
    save(out/'map.json',data)
    print('map reproduced, view count',len(views),'side tests',vis['side_hit'],vis['side_unknown'],
          'region comparison',all_regions,here_id,same_as_robot,flush=True)
    # All semantic or privileged data starts here, strictly post hoc.
    import ch4_occlusion_replay as rp
    import quaternion
    rp.setup(source)
    try:
        state=rp.agent.get_state()
        pos0=state.position.astype(float).copy()
        q0=state.rotation.normalized()
        rot=quaternion.as_rotation_matrix(q0)
        def world(pos):
            return pos0+rot@np.array([-pos[1],0.,-pos[0]])
        for k in range(t+1):
            if k in keys:
                rec,im,z,lab,_=rp.frame(k)
                check(rec['rgb'] and rec['depth'],'hash mismatch')
                pose,R,depth=frames[k]
                ret=depth[2::4,2::4]
                valid=(ret>.5)&(ret<5.)
                pts=pose+(vol.rays@R.astype(np.float32).T)[valid]*ret[valid,None]
                cells=np.rint((pts-vol.origin)/loc.G).astype(np.int32)
                ids=lab[2::4,2::4][valid]
                for cell in hist:
                    hist[cell].update(map(int,ids[(cells==cell).all(axis=1)]))
            if k<t:rp.act(rp.actions[k])
        error=float(np.linalg.norm(world(start)[[0,2]]-np.array(rec['xyz'])[[0,2]]))
        check(error<.001,'world-to-relative transform')
        data.update(real_goals=frame_stats(lab,rp.targets),transform_error_m=error,goals=rp.targets)
        Image.fromarray(im).save(out/'actual.png')
        def name(sid):
            return rp.table.get(int(sid),rp.table.get(str(sid),{})).get('category','unknown')
        data['hit_sources']=[dict(cell=list(idx),xyz=vol.origin+np.array(idx)*loc.G,
                                 sources={str(s):[name(s),n] for s,n in counter.items()}) for idx,counter in hist.items()]
        for row in views+alternatives:
            pos=world(row['xy'])
            pos[1]=rec['xyz'][1]
            st=rp.agent.get_state()
            st.position=pos
            st.rotation=q0*quaternion.from_rotation_vector([0,np.radians(row['yaw']),0])
            st.sensor_states={}
            rp.agent.set_state(st,True)
            for _ in range(round(abs(row['pitch'])/30)):
                rp.act(4 if row['pitch']>0 else 5)
            entry,im,z,lab,_=rp.frame(None,False)
            row.update(world=entry,navigable=bool(rp.eng.pathfinder.is_navigable(pos)),
                       visible_goals=frame_stats(lab,rp.targets))
            if 'region' in row:
                Image.fromarray(im).save(out/('alt_%d.png'%row['id']))
                continue
            Image.fromarray(im).save(out/('virtual_%d.png'%row['id']))
            # Project all sampled support points using the actual simulated sensor transform.
            q=quaternion.as_rotation_matrix(np.quaternion(*entry['q']))
            w=np.array([world(s)+[0,s[2]+rec['xyz'][1]-pos0[1]-(vol.h-loc.BODY_H),0] for s in samples])
            rel=(w-entry['cam'])@q
            z0=-rel[:,2]
            uu=np.floor(320+vol.focal*rel[:,0]/z0).astype(int)
            vv=np.floor(240-vol.focal*rel[:,1]/z0).astype(int)
            check(((uu>=0)&(uu<640)&(vv>=0)&(vv<480)&(z0>0)).all(),'sample projection')
            row.update(projection_uv=np.c_[uu,vv],projected_ids=lab[vv,uu],depth_lead_m=z0-z[vv,uu],
                       sources=[dict(hist[tuple(i)]) if h else {} for i,h in zip(row['first'],row['hit'])])
            print(row['id'],row['xy'],row['lower'],row['upper'],row['dense_hits'],row['visible_goals'],
                  row['navigable'],row['projected_ids'],flush=True)
        data['classes']={str(int(s)):name(s) for row in views for s in row['projected_ids']}
        save(out/'visibility.json',data)
    finally:
        if rp.eng is not None:rp.eng.close()


if __name__=='__main__':
    run(*[Path(s).resolve() for s in sys.argv[1:4]],int(sys.argv[4]),'--compare-regions' in sys.argv[5:])
