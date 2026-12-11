"""Source-only GP robot-camera scores. Read no achieved endpoint during selection."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree

EXPECTED_PANEL='3a6fc68979ab720605bea9c04cce31164ea4781d48b98fa22ae9893d6244695e'
METHODS=('original','area','area_cost','area_occlusion','area_occlusion_cost')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,item):
    with path.open('x') as f:json.dump(item,f,indent=2,allow_nan=False)


def background(depth,mask):
    h,w=depth.shape;v,u=np.indices((h,w));f=.5*w/math.tan(math.radians(79.)/2)
    keep=(~mask)&np.isfinite(depth)&(depth>.5)&(depth<5.)
    z=depth[keep];return np.stack(((u[keep]+.5-w/2)*z/f,(h/2-v[keep]-.5)*z/f,-z),axis=1)


def projected_zbuffer(points,commands):
    theta=0.;eye=np.zeros(3)
    for a in commands:
        if a==1:eye+=.25*np.array([math.sin(theta),0.,-math.cos(theta)])
        elif a in (2,3):theta+=math.radians(-30. if a==2 else 30.)
        else:raise ValueError('Invalid action')
    dx=points-eye;z=dx[:,0]*math.sin(theta)-dx[:,2]*math.cos(theta);right=dx[:,0]*math.cos(theta)+dx[:,2]*math.sin(theta)
    valid=z>1.e-5;z=z[valid];f=32./math.tan(math.radians(79.)/2)
    u=np.floor(32.+f*right[valid]/z).astype(np.int64);v=np.floor(24.-f*dx[valid,1]/z).astype(np.int64);inside=(u>=0)&(u<64)&(v>=0)&(v<48)
    out=np.full((48,64),np.inf);np.minimum.at(out,(v[inside],u[inside]),z[inside]);return out


def select(spec,casedir,reference):
    import open3d as o3d
    start=time.perf_counter();cpu=time.process_time();src=Path(spec['source']);assert digest(src)==spec['source_sha']
    with np.load(src) as a:cloud=background(a['depth'],a['predicted_mask'].astype(bool))
    knobs=json.loads((casedir/'transform.json').read_text());center=np.array(knobs['center_camera']);scale=knobs['scale_per_m'];seqs=spec['commands'];assert len(seqs)==14
    with np.load(casedir/'input.npz') as a:tree=cKDTree(a['points'])
    rays={k:reference.rays(v,center,scale) for k,v in seqs.items()};zbuf={k:projected_zbuffer(cloud,v) for k,v in seqs.items()}
    source_files=[src,casedir/'input.npz',casedir/'transform.json'];candidates={k:dict(commands=v,actions=len(v),background_raster_cells=int(np.isfinite(zbuf[k]).sum()),draws=[]) for k,v in seqs.items()}
    for i in range(16):
        path=casedir/f'mesh_{i:02d}.npz';source_files.append(path)
        with np.load(path) as mesh:
            scene=o3d.t.geometry.RaycastingScene(nthreads=2);scene.add_triangles(o3d.core.Tensor(mesh['verts'].astype(np.float32)),o3d.core.Tensor(mesh['faces'].astype(np.uint32)))
        for j,(key,grid) in enumerate(rays.items()):
            t=scene.cast_rays(o3d.core.Tensor(grid),nthreads=2)['t_hit'].numpy();hit=np.isfinite(t)&(t>=.5*scale)&(t<=5.*scale)
            xyz=grid[hit,:3]+grid[hit,3:]*t[hit,None];n=len(xyz)
            if n:
                xyz=xyz+.01*np.random.default_rng([0,i,j]).standard_normal(xyz.shape);sq=tree.query(xyz)[0]**2
            else:sq=np.empty(0)
            visible=t[hit]/scale<=zbuf[key][hit]+.10; nvis=int(visible.sum());power=float(sq.sum())/(64*48);occ=float(sq[visible].sum())/(64*48)
            candidates[key]['draws'].append(dict(hits=n,visible_after_occlusion=nvis,known_background_at_hits=int(np.isfinite(zbuf[key][hit]).sum()),mean=float(np.mean(sq)) if n else None,area=power,area_occlusion=occ))
    ref=json.loads((casedir/'geometry.json').read_text());scores={m:{} for m in METHODS};residual=[]
    for key,z in candidates.items():
        records=z['draws'];n=z['actions'];means=[q['mean'] for q in records];
        if all(v is not None for v in means):scores['original'][key]=float(np.mean(means))
        for m in ('area','area_occlusion'):
            score=float(np.mean([q[m] for q in records]));scores[m][key]=score;scores[m+'_cost'][key]=score/(1+n)
        if key in ref['scores'] and key in scores['original']:residual.append(abs(ref['scores'][key]-scores['original'][key]))
    if set(ref['scores'])!=set(scores['original']) or max(residual,default=0)>1.e-5:raise ValueError('Original objective not reproduced')
    chosen={m:min(s,key=lambda k:(-s[k],len(seqs[k]),k)) if s else None for m,s in scores.items()};assert chosen['original']==ref['chosen']
    return dict(uid=spec['uid'],cohort=spec['cohort'],scene=spec['scene'],row_index=spec['row_index'],category=spec['category'],chosen=chosen,scores=scores,candidates=candidates,source_hashes={str(p):digest(p) for p in source_files},reference_max_abs_difference=max(residual,default=0),cpu_s=time.process_time()-cpu,wall_s=time.perf_counter()-start)


def main():
    import sys
    ap=argparse.ArgumentParser();ap.add_argument('panel',type=Path);ap.add_argument('geometry',type=Path);ap.add_argument('frozen_code',type=Path);ap.add_argument('out',type=Path);args=ap.parse_args();assert digest(args.panel)==EXPECTED_PANEL
    sys.path.insert(0,str(args.frozen_code.parent));modspec=importlib.util.spec_from_file_location('gp_camera_control',args.frozen_code);ref=importlib.util.module_from_spec(modspec);modspec.loader.exec_module(ref)
    args.out.mkdir(exist_ok=False,parents=True);spec=json.loads(args.panel.read_text());register={r['uid']:r for r in spec['entries']};chosen=[]
    save(args.out/'design.json',dict(panel_sha256=EXPECTED_PANEL,registration_sha256=digest(Path(__file__)),reference_sha256=digest(args.frozen_code),selected_uids=spec['chosen'],methods=METHODS,source_depth_metric='0.5<z<5m outside predicted source mask',background='all source pixels, nearest in 64x48 predicted target-camera raster, unknown retained',depth_tolerance_m=.10,noise='same per draw/camera/point as fixed original',cost='1+primitive action count; at stay denominator=1',failed_draw='baseline uses original all 16 nonempty; alternate methods use zero utility on empty draws within mean over 16',tie='larger score then fewer actions then lexical camera key',endpoint_inputs_read=False))
    for uid in spec['chosen']:
        result=select(register[uid],args.geometry/uid,ref);path=args.out/f'{uid}.json';save(path,result);chosen.append(dict(uid=uid,choice=result['chosen'],output_sha256=digest(path)));print(uid[:10],result['chosen'],flush=True)
    save(args.out/'sealed_choices.json',dict(design_sha256=digest(args.out/'design.json'),selection=chosen))


if __name__=='__main__':main()
