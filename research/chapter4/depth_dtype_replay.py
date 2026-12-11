"""Counterfactual two-frame map readout with one deployed cast removed."""
import argparse
import ast
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np
from voxel_context_source import HISTORICAL, POLICY, digest, literal_priors, put

VOXEL=.25
ALIASES={"bed":"bed","chair":"chair","sofa":"couch","plant":"potted plant",
         "toilet":"toilet","tv_monitor":"tv"}


def own_literal(path, name):
    for n in ast.walk(ast.parse(path.read_text())):
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Attribute) and t.attr==name for t in n.targets):
            return ast.literal_eval(n.value)
    raise ValueError("Missing native field "+name)


def deploy_depth(raw):
    from depth_camera_filtering import filter_depth
    return filter_depth((np.clip(raw,.5,5)-.5)/4.5,blur_type=None)*4.5+.5


def sparse_surface(grid, rgb, depth, K, E):
    """Use native Open3D integration and check the sparse half-open cube lookup."""
    import open3d as o3d
    t=o3d.core
    k=t.Tensor(K.astype(np.float64))
    e=t.Tensor(E.astype(np.float64))
    dep=o3d.t.geometry.Image(t.Tensor(depth.astype(np.float32)))
    col=o3d.t.geometry.Image(t.Tensor(rgb.astype(np.float32)))
    blocks=grid.compute_unique_block_coordinates(dep,k,e,1.,5.,trunc_voxel_multiplier=1.)
    grid.integrate(blocks,dep,col,k,e,1.,5.)
    idx,_=grid.hashmap().find(blocks)
    center=grid.voxel_coordinates_and_flattened_indices(idx)[0].numpy().astype(np.float32)
    h,w=depth.shape
    yy,xx=np.indices((h,w),dtype=np.float32)
    cam=np.stack([(xx-K[0,2])/K[0,0]*depth,(yy-K[1,2])/K[1,1]*depth,depth],axis=-1).astype(np.float32)
    R=E[:3,:3].astype(np.float32); shift=E[:3,3].astype(np.float32)
    points=(cam-shift)@R
    valid=(depth>0)&(depth<5)
    valid_points=points[valid]
    cube=np.floor(valid_points/VOXEL+.5).astype(np.int32)
    unique=np.unique(cube,axis=0)
    by_key={tuple(v):i for i,v in enumerate(np.rint(center/VOXEL).astype(np.int32))}
    sample=np.linspace(0,len(cube)-1,min(128,len(cube)),dtype=int)
    for pos,key in zip(valid_points[sample],cube[sample]):
        brute=np.flatnonzero(np.all((center-VOXEL/2<=pos)&(pos<center+VOXEL/2),axis=1))
        fast=by_key.get(tuple(key))
        if (fast is None)!=(brute.size==0) or (brute.size and fast!=brute[0]):
            raise ValueError("Half-open projection does not match native cube predicate")
    keep=[by_key[tuple(k)] for k in unique if tuple(k) in by_key]
    xyz=center[keep]
    camxyz=xyz@R.T+shift
    uv=camxyz@K.astype(np.float32).T
    with np.errstate(divide="ignore",invalid="ignore"):
        u=np.nan_to_num(uv[:,0]/uv[:,2],posinf=-1,neginf=-1,nan=-1).astype(np.int64)
        v=np.nan_to_num(uv[:,1]/uv[:,2],posinf=-1,neginf=-1,nan=-1).astype(np.int64)
    visible=(uv[:,2]>0)&(uv[:,2]<5)&(v>=0)&(v<h)&(u>=0)&(u<w)
    return np.rint(xyz[visible]/VOXEL).astype(np.int32),v[visible],u[visible],cam,valid,len(sample)


def native_winners(st, tile_keys, instance, cam, valid, depth, K, obs_range):
    import torch
    from scipy.spatial import ConvexHull,QhullError
    vols,dens={},{}
    for tid in range(21):
        mask=np.any(tile_keys==tid,axis=2)&valid
        pts=cam[mask]
        try:v=ConvexHull(pts).volume if len(pts)>=4 else 0.
        except QhullError:v=0.
        vols[tid]=v
        dens[tid]=len(pts)/v if v>0 else 0.
    # Preserve the native float patch keys and native tensor-method semantics.
    keys=tile_keys.astype(np.float32)
    nums=st.instance_num(keys,torch.tensor(instance))
    outputs={}
    for arm,d in [("native",depth.astype(np.int32)),("float",depth)]:
        conf,quality=st.compute_confidence_from_depth_torch(torch.from_numpy(d),K[0,0],K[1,1],K[0,2],K[1,2],
            best_distance=obs_range,min_distance=0,max_distance=2.5,alpha=.25,gamma=.05,
            w_d=.8,w_yaw=.1,w_pitch=.1,without_depth=True,device="cpu")
        levels=[st.get_scene_level_score(keys,nums,vols,quality),st.get_area_level_score(keys,nums,vols,dens,quality),
                st.get_objects_level_score(keys,nums,dens,quality)]
        outputs[arm]=tuple(np.stack([p[i].numpy() for p in levels],axis=-1) for i in range(2))+(conf.numpy(),)
    return outputs


def update_memory(memory,xyz,ids,qualities,conf):
    new=old=wins=0
    per_level=np.zeros(3,dtype=int)
    before={}
    for k,features,q,c in zip(map(tuple,xyz.tolist()),ids,qualities,conf):
        previous=memory.get(k)
        if previous is None:
            memory[k]=(features.copy(),q.copy(),float(c));new+=1
            continue
        old+=1
        f0,q0,c0=previous
        take=q>q0
        before[k]=take.copy()
        wins+=int(c>c0);per_level+=take
        memory[k]=(np.where(take,features,f0),np.maximum(q,q0),max(float(c),c0))
    return dict(new_cells=new,revisited_cells=old,revisits_quality_wins=per_level.tolist(),
                revisits_confidence_wins=wins),before


def normalized(x):
    return x/np.maximum(1e-9,np.linalg.norm(x,axis=-1,keepdims=True))


def measure(mem,vecs,texts,text_vectors,prior,room_vectors):
    pos=sorted(mem)
    ids=np.stack([mem[p][0] for p in pos])
    conf=np.array([mem[p][2] for p in pos])
    x=normalized(vecs[ids])
    per_text=(x@normalized(text_vectors).T).max(axis=1)
    gi=[[texts.index(w) for w in group] for group in prior["attributes"]]
    groups=np.stack([per_text[:,i]@np.array(w) for i,w in zip(gi,prior["probability"])],axis=1)
    raw=groups.sum(axis=1)
    lo,hi=raw.min()**2,raw.max()**2
    scaled=(raw**2-lo)/(hi-lo) if hi!=lo else raw
    gain=(1-conf)*scaled
    layer_labels=np.argmax(x@normalized(room_vectors).T,axis=-1)
    # Deployed S=3 majority with ties resolved by the first scale.
    room=np.where(layer_labels[:,1]==layer_labels[:,2],layer_labels[:,1],layer_labels[:,0])
    return pos,ids,conf,groups,raw,gain,room


def rank_summary(a,b):
    from scipy.stats import spearmanr,rankdata
    if len(a)==0:return {"n":0}
    corr=spearmanr(a,b)[0] if np.ptp(a)>0 and np.ptp(b)>0 else None
    k=min(10,len(a))
    # Stable voxel-coordinate lexicographic tie break (already sorted).
    topa=set(np.argsort(-a,kind="stable")[:k]);topb=set(np.argsort(-b,kind="stable")[:k])
    ranka=rankdata(-a,method="average");rankb=rankdata(-b,method="average")
    return dict(n=len(a),rho=None if corr is None else float(corr),top_k=k,
        topk_overlap=len(topa&topb),mean_absolute_rank_shift=float(np.abs(ranka-rankb).mean()),
        max_absolute_rank_shift=float(np.abs(ranka-rankb).max()))


def evaluate_case(r, a, model):
    import open3d as o3d
    import torch
    from PIL import Image
    from vlfm.mapping.openfusion.state import CFState
    from vlfm.utils.geometry_utils import xyz_yaw_pitch_roll_to_extrinsic
    st=object.__new__(CFState);st.depth_scale=1.
    t=o3d.core
    grid=o3d.t.geometry.VoxelBlockGrid(("tsdf","weight","color"),(t.float32,)*3,((1,),(1,),(3,)),
        VOXEL,1,2048,device=t.Device("CPU:0"))
    prior=model["priors"][ALIASES[r["category"]]]
    obs_range=model["ranges"][ALIASES[r["category"]]]
    m={"native":{},"float":{}}
    vecs=[]
    first_roi=set()
    frames=[]
    folder=Path(r["source_dir"])
    f=640/(2*np.tan(np.deg2rad(79)/2));K=np.array([[f,0,320],[0,f,240],[0,0,1.]])
    start=time.monotonic()
    for j,name in enumerate(("stay","left")):
        pre=a.cache/(r["row_sha256"]+"_"+name)
        inputs=np.load(pre.with_suffix(".npz"))
        witness=json.loads(pre.with_suffix(".json").read_text())
        rgb=np.asarray(Image.open(folder/(name+".png")).convert("RGB"))
        if digest(rgb.tobytes())!=witness["rgb_sha256"]:raise ValueError("Cached input differs")
        snap=np.load(folder/(name+".npz"))
        cut=snap["predicted_mask"];depth=deploy_depth(snap["depth"])
        yaw=np.deg2rad(30*(-r["right_turns"]+j))
        E=xyz_yaw_pitch_roll_to_extrinsic(np.array([0.,0.,.88]),yaw,0.,0.)
        xyz,v,u,cam,valid,ncheck=sparse_surface(grid,rgb,depth,K,E)
        wi=native_winners(st,inputs["patch_keys"],inputs["instance_map"],cam,valid,depth,K,obs_range)
        vecs.extend(inputs["features"])
        if j==0:first_roi.update(tuple(key) for key in xyz[cut[v,u]].tolist())
        frow=dict(view=name,projected_cells=len(xyz),source_roi_cells=len(first_roi),cube_checks=ncheck,
                  yaw_deg=float(np.rad2deg(yaw)),height=.88,grid=.25,mask_pixels=int(cut.sum()))
        changed=(wi["float"][0]!=wi["native"][0])
        frow["pixel_keys_changed_in_frame"]=changed.sum(axis=(0,1)).tolist()
        near=(depth>0)&(depth<1)
        frow["keys_changed_in_submeter_pixels"]=changed[near].sum(axis=0).tolist()
        frow["keys_changed_in_at_least_1m_pixels"]=changed[~near].sum(axis=0).tolist()
        frow["confidence_abs_change_by_depth"]={key:float(np.abs(wi["native"][2][sel]-wi["float"][2][sel]).mean()) if sel.any() else None
            for key,sel in [("submeter",near),("at_least_1m",~near)]}
        frow["pixel_keys_changed_in_current_mask"]=changed[cut].sum(axis=0).tolist()
        frow["original_zero_quality_in_mask"]=(wi["native"][1][cut]==0).sum(axis=0).tolist()
        frow["paired_scaled_quality_abs_delta_in_mask"]=(np.abs(wi["float"][1][cut]-wi["native"][1][cut]).mean(axis=0).tolist() if cut.any() else None)
        frow["projected_keys_changed"]=changed[v,u].sum(axis=0).tolist()
        old_wins={}
        for arm,(ids,q,confidence) in wi.items():
            frow[arm],old_wins[arm]=update_memory(m[arm],xyz,ids[v,u]+21*j,q[v,u],confidence[v,u])
        assert set(old_wins["native"])==set(old_wins["float"])
        frow["revisit_winner_decision_changed"]=(np.stack([old_wins["native"][k]!=old_wins["float"][k] for k in old_wins["native"]]).sum(axis=0).tolist() if old_wins["native"] else [0,0,0])
        qa=measure(m["native"],np.asarray(vecs),model["texts"],model["text_vectors"],prior,model["room_vectors"])
        qb=measure(m["float"],np.asarray(vecs),model["texts"],model["text_vectors"],prior,model["room_vectors"])
        pos,ids0,c0,g0,s0,gn,room0=qa;pos1,ids1,c1,g1,s1,gf,room1=qb
        assert pos==pos1
        roi=np.array([p in first_roi for p in pos])
        frow["retained_keys_changed"]=(ids0!=ids1).sum(axis=0).tolist()
        frow["retained_keys_changed_in_source_roi"]=(ids0[roi]!=ids1[roi]).sum(axis=0).tolist()
        frow["n_mapped_cells"]=len(pos)
        for label,subset in [("all",np.ones(len(pos),bool)),("source_roi",roi)]:
            delta=g1[subset]-g0[subset]
            frow[label+"_group_cosine_abs_change"]=np.abs(delta).mean(axis=0).tolist() if len(delta) else None
            frow[label+"_group_cosine_signed_change"]=delta.mean(axis=0).tolist() if len(delta) else None
        assert np.isfinite(gn).all() and np.isfinite(gf).all()
        # Match the original height gate for top informative voxels; here count all in height range including those below threshold.
        height=np.asarray([p[2]*VOXEL for p in pos])
        hmask=(height>.1)&(height<2.5)
        native_room_output=(height>.44)&(height<2.)
        frow["room_labels_changed"]=int((room0[native_room_output]!=room1[native_room_output]).sum())
        frow["room_label_denominator"]=int(native_room_output.sum())
        frow["room_labels_changed_in_source_roi"]=int((room0[native_room_output&roi]!=room1[native_room_output&roi]).sum())
        frow["raw_target_prior_rank"]=rank_summary(s0,s1)
        frow["voxel_gain_rank_in_height_range"]=rank_summary(gn[hmask],gf[hmask])
        native_candidates=(gn>.01)&hmask
        float_candidates=(gf>.01)&hmask
        frow["semantic_gain_gate"]=dict(native=int(native_candidates.sum()),floating=int(float_candidates.sum()),
                                         disagreement=int((native_candidates!=float_candidates).sum()))
        if getattr(a,"station",False):
            frow["station"]=a.station(grid,K,qa,qb,st,obs_range)
        frames.append(frow)
    return dict(row_sha256=r["row_sha256"],category=r["category"],scene=r["scene"],fold=r["fold"],
                wall_s=time.monotonic()-start,frames=frames)


def main(a):
    os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="2",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    if a.station:
        from depth_station import station
        a.station=station
    os.chdir(POLICY);sys.path[:]=[str(POLICY),*filter(None,json.loads(HISTORICAL.read_text())["paths"])]
    import cv2
    import torch
    cv2.setNumThreads(1);torch.set_num_threads(2)
    cases=json.loads(a.cases.read_text())
    path=POLICY/"vlfm/policy/itm_policy.py"
    z=np.load(a.cache/"text_0.npz")
    model=dict(texts=z["text"].tolist(),text_vectors=z["features"],priors=literal_priors(path),
               ranges=own_literal(path,"_objects_observation_dict"),rooms=own_literal(path,"room_candidate"))
    a.out.mkdir(parents=True,exist_ok=True)
    room_path=a.out/"room_vectors.npy"
    if room_path.is_file():
        model["room_vectors"]=np.load(room_path)
    else:
        from lavis.models import load_model_and_preprocess
        m,_,tx=load_model_and_preprocess("clip_feature_extractor",model_type="ViT-B-32",is_eval=True,device=torch.device("cpu"))
        with torch.inference_mode():
            model["room_vectors"]=m.extract_features({"text_input":tx["eval"](model["rooms"])}).float().numpy()
        np.save(room_path,model["room_vectors"],allow_pickle=False)
    for r in cases["fit"]+cases["development"]:
        out=a.out/(r["row_sha256"]+".json")
        if out.exists():continue
        if not all((a.cache/(r["row_sha256"]+"_"+v+".json")).is_file() for v in ["stay","left"]):continue
        put(out,evaluate_case(r,a,model))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("cases","cache","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--station",action="store_true")
    main(p.parse_args())
