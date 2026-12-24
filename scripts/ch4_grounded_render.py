"""Post-terminal virtual station audit. Never imported by a policy.

python -B scripts/ch4_grounded_render.py RUN REBUILD OUT STEP --measured-pose --local-floor --ray-regions
"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import ch4_visibility_audit as audit
from ch4_assoc_env import save, check, digest
from ch4_sector_live import check_shot
import ch4_local_sector as loc


def verify(run, rebuild, out, t):
    # Reproduce the logged old report, then the new report without annotations.
    _, context = audit.capture(audit.run, run, rebuild, out, t, True)
    g, frames, start, plan = (context[k] for k in ('g','frames','start','plan'))
    info = context['new']
    check(plan and len(info['landing_cells']), 'no landings')
    keys, trail = loc._keys(frames, g['center'], g['height'])
    v = loc._Volume(g,start,local_floor=True)
    for i in keys:
        v.integrate(*frames[i])
    report = {}
    _, areas = audit.capture(v.navigation,start,trail,report,regional=True,region_geometry=g)
    check(all(info[k]==r for k,r in report.items()), 'mismatched volumes')
    np.savez_compressed(out/'plan_map.npz',origin=v.origin,G=loc.G, **{k:areas[k] for k in
        ('wall','body','cuts','split','ok','visible','patch','road')})
    slots = {loc.route.cell(q.xy):name for name,q in zip('ABC',plan.goals)}
    planned = []
    for cell in info['landing_cells']:
        slot = slots.get(tuple(cell))
        xy = (np.array(cell)-loc.route.O)*loc.G
        if loc.route.cell(start)==tuple(cell):
            xy = start
        shot = info['shots'][slot] if slot else loc.aim(g,xy)
        if 'measured_candidate' in info and np.linalg.norm(xy-start)<1e-6:
            shot = info['measured_candidate']
        rid = int(v.regions[tuple(np.rint((xy-v.origin[:2])/loc.G).astype(int))])
        planned.append(dict(slot=slot,xy=xy,region=rid,yaw=float(shot['yaw']),pitch=float(shot['pitch'])))
    check(len(planned)==len(info['landing_cells']),'missing poses')
    # Only here may the renderer and independent semantic annotations be used.
    import ch4_occlusion_replay as rp
    import quaternion
    rp.setup(run)
    try:
        state=rp.agent.get_state()
        pos0,q0=state.position.astype(float).copy(),state.rotation.normalized()
        rot=quaternion.as_rotation_matrix(q0)
        for k in range(t):
            rp.act(rp.actions[k])
        rec,_,_,_,_=rp.frame(t)
        check(rec['rgb'] and rec['depth'],'logged sensor disagreement')
        def world(x):
            p=pos0+rot@np.array([-x[1],0.,-x[0]])
            p[1]=rec['xyz'][1]
            return p
        check(np.linalg.norm(world(start)-rec['xyz'])<.001,'world transform')
        for idx,row in enumerate(planned):
            xy = row['xy']
            p = world(xy)
            st=rp.agent.get_state()
            st.position=p
            st.rotation=q0*quaternion.from_rotation_vector([0,np.radians(row['yaw']),0])
            st.sensor_states={}
            rp.agent.set_state(st,True)
            for _ in range(round(abs(row['pitch'])/30)):
                rp.act(4 if row['pitch']>0 else 5)
            actual,im,raw,lab,_=rp.frame(None,False)
            y,a=np.radians([row['yaw'],row['pitch']])
            c,s,cp,sp=np.cos(y),np.sin(y),np.cos(a),np.sin(a)
            axes=np.array([[s,c*sp,c*cp],[-c,s*sp,s*cp],[0,-cp,sp]])
            depth=np.where(raw<=.5,0.,np.minimum(raw,5.))
            frame=(np.r_[xy,g['height']],axes,depth)
            valid=check_shot(frame,g['surface'],g['focal'])
            vis=audit.frame_stats(lab,rp.targets)
            provenance=[]
            for side,offset in enumerate((0,608)):
                vv,uu=np.mgrid[0:480,offset:offset+32]
                u,w=(uu+.5-320)/g['focal'],(vv+.5-240)/g['focal']
                z=depth[vv,uu]
                heights=loc.BODY_H+z*(axes[2,0]*u+axes[2,1]*w+axes[2,2])
                unknown=(z<.5)|~np.isfinite(z)
                near=(~unknown)&(np.abs(heights)>.05)&(np.abs(z*u)<.6)
                why={}
                for key,mask in [('near',near),('unknown',unknown)]:
                    check(int(mask.sum())==valid['sides'][side][key],'side masks')
                    ids,counts=np.unique(lab[vv,uu][mask],return_counts=True)
                    why[key]={str(int(j)):dict(px=int(n),category=rp.table.get(int(j),{}).get('category','unknown'))
                              for j,n in zip(ids,counts)}
                provenance.append(why)
            snap=rp.eng.pathfinder.snap_point(p)
            if np.isfinite(snap).all():
                row.update(navmesh_offset_m=float(np.linalg.norm((p-snap)[[0,2]])),
                           navmesh_y_delta_m=float(snap[1]-p[1]))
            row.update(side_evidence=provenance)
            row.update(navigable=bool(rp.eng.pathfinder.is_navigable(p)),goals=vis,check=valid,
                       target_pixels=sum(x['px'] for x in vis.values()),pose=actual)
            if row['slot'] or row['region']==v.preferred:
                name='view_'+(row['slot'] or str(idx))+'.png'
                Image.fromarray(im).save(out/name)
                row['image']=name
        summary=dict(t=t,station_count=len(planned),preferred=v.preferred,
                     visible=sum(r['target_pixels']>0 for r in planned),
                     navigable=sum(r['navigable'] for r in planned),
                     view_pass=sum(r['check']['valid'] for r in planned),
                     joint=sum(r['navigable'] and r['check']['valid'] and r['target_pixels']>0 for r in planned))
        save(out/'render.json',dict(script=digest(__file__),source=digest(out/'comparison.json'),
             run=str(run),summary=summary,views=planned))
        print(summary)
        for row in planned:
            if row['slot']:
                print(row['slot'],row['xy'],row['navigable'],row['goals'],row['check'])
    finally:
        if rp.eng is not None:
            rp.eng.close()


if __name__=='__main__':
    verify(*(Path(x).resolve() for x in sys.argv[1:4]),int(sys.argv[4]))
