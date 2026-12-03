"""Exercise the logical CFState sidecar on native multi-block, empty and incompatible maps."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np

from build_episode_index import checksum
from semantic_state_sidecar import blocks, check, pack, restore_sidecar, save_sidecar


def run(arm,out):
    src=Path(json.loads((arm/"launch.json").read_text())["policy_root"])
    source=src/"vlfm/mapping/openfusion/state.py"
    manifest=json.loads((src.parent/"source_manifest.json").read_text())
    check(manifest["files"]["vlfm/mapping/openfusion/state.py"]==checksum(source), "Unexpected map implementation")
    selector=json.loads((arm/"selected.json").read_text())
    sys.dont_write_bytecode=True
    sys.path.append(str(Path(selector["package_origins"]["torch"]).parent.parent))
    spec=importlib.util.spec_from_file_location("audited_bmn_cfstate",source)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    check(Path(m.o3d.__file__).resolve()==Path(selector["package_origins"]["open3d"]).resolve(),
          "Unexpected native Open3D")
    oc=m.o3c
    def fresh(voxel=.05):
        return m.CFState(np.eye(3),1000,5,.1,voxel_size=voxel,block_resolution=2,block_count=12,dim=3,device="CPU:0")
    key=lambda *coords: oc.Tensor([coords],oc.int32)
    geom=[(10,2,-2),(-4,6,1),(3,-5,0)]
    s=fresh()
    for i,k in enumerate(geom,1):
        ids,_=s.world.hashmap().activate(key(*k))
        slot=int(ids[0].item())
        for attr,w in (("tsdf",1),("weight",1),("color",3)):
            s.world.attribute(attr)[slot]=oc.Tensor.full((2,2,2,w),float(i),oc.float32)
        s.emb_keys[slot]=m.torch.tensor([7*i,8 if i==2 else 0,21])
    for i in (7,8,14,21,29):
        s.embedding_book[i]=m.torch.tensor([i,-i,2*i],dtype=m.torch.float32)
        if i!=29:
            s.count[i]=i
    s.count[27]=4
    s.embedding_book[30,0]=-0.0
    for name,ks,values in (("conf_hash_map",[(-2,1,4),(9,0,0)],[[.5],[0.]]),
                           ("hash_scale_score",[(9,0,0),(5,1,2)],[[.1,.2,.3],[.0,.0,.0]])):
        table=getattr(s,name)
        table.insert(oc.Tensor(ks,oc.int32),oc.Tensor(values,oc.float32))
    s.poses=[np.eye(4,dtype=np.float32),np.eye(4,dtype=np.float32)]
    s.image_count=4; s.compute_count=3; s.agent_height=np.float32(-.2)
    base=out/"world.npz"; side=out/"semantic.npz"
    s.save(str(base)); save_sidecar(s,side)
    original=pack(s)
    # Reindex the base world by forcing active spatial keys into different
    # buffer slots. All written TSDF/weight/color values come from the actual saved base.
    t=fresh()
    t.load(str(base))
    old=t.world
    fresh_geometry=fresh().world
    dummy=[(100+i,100+i,100+i) for i in range(5)]
    fresh_geometry.hashmap().activate(oc.Tensor(dummy,oc.int32))
    for k in geom[::-1]:
        new,_=fresh_geometry.hashmap().activate(key(*k))
        prev,ok=old.hashmap().find(key(*k))
        check(ok[0].item(),"Missing archived key")
        for attr in ("tsdf","weight","color"):
            fresh_geometry.attribute(attr)[int(new[0].item())]=old.attribute(attr)[int(prev[0].item())]
    fresh_geometry.hashmap().erase(oc.Tensor(dummy,oc.int32))
    t.world=fresh_geometry
    original_slots,logical=blocks(s.world.hashmap())
    restored_slots,logical_new=blocks(t.world.hashmap())
    check(np.array_equal(logical,logical_new) and np.all(original_slots!=restored_slots),"Slot permutation not exercised")
    t.count[99]=9
    restore_sidecar(t,side)
    after=pack(t)
    def same(a,b):
        return set(a)==set(b) and all(np.array_equal(a[k],b[k]) and a[k].dtype==b[k].dtype for k in a)
    logical_same=same(original,after)
    check(logical_same,"Logical recovered map differs")
    def continue_original(state):
        current=m.torch.unique(state.emb_keys)
        ids,_=state.update_embedding_book(m.torch.tensor([[2.,4.,1.],[7.,3.,5.]]),current[current!=0])
        return [int(i) for i in ids]
    ia=continue_original(s); ib=continue_original(t)
    check(ia==ib and same(pack(s),pack(t)),"Native feature-allocation continuation diverged")
    def rejection(state,archive_path):
        before=state.emb_keys
        try:
            restore_sidecar(state,archive_path)
        except ValueError as exc:
            check(before is state.emb_keys,"Rejected archive mutated receiver")
            return str(exc)
        raise AssertionError("Incompatible archive unexpectedly restored")
    with np.load(side,allow_pickle=False) as z:
        damaged={k:z[k] for k in z.files}
    damaged["counts"][0]+=2
    corrupt=out/"damaged.npz"
    with corrupt.open("xb") as f:
        np.savez(f,**damaged)
    corruption_failure=rejection(t,corrupt)
    # Vary only the native geometry's metric scale and copy the full voxel
    # field. The receiver deliberately retains its original CFState config.
    bad=fresh(.1)
    bad.voxel_size=t.voxel_size
    bad.trunc=t.trunc
    bad.poses=t.poses
    for k in geom:
        dst,_=bad.world.hashmap().activate(key(*k))
        current,ok=t.world.hashmap().find(key(*k))
        check(ok[0].item(),"Missing test key")
        for attr in ("tsdf","weight","color"):
            bad.world.attribute(attr)[int(dst[0].item())]=t.world.attribute(attr)[int(current[0].item())]
    wrong_scale_failure=rejection(bad,side)
    # A changed TSDF with identical coordinates must invalidate the sidecar.
    t.world.attribute("tsdf")[int(restored_slots[0])]=oc.Tensor.full((2,2,2,1),12.,oc.float32)
    geometry_failure=rejection(t,side)
    # Embedding allocation in the deployed updater scans even inactive rows.
    # Reject orphan associations rather than lose them across slot reassignment.
    clean=fresh(); clean.emb_keys[4,1]=2
    try:
        pack(clean)
    except ValueError as exc:
        orphan_failure=str(exc)
    else:
        raise AssertionError("Accepted inactive nonzero associations")
    empty=fresh(); empty_out=out/"empty.npz"; save_sidecar(empty,empty_out)
    empty_copy=fresh();empty_copy.image_count=99;empty_copy.compute_count=8
    restore_sidecar(empty_copy,empty_out)
    check(same(pack(empty),pack(empty_copy)) and not hasattr(empty_copy,"compute_count"),"Empty restore failed")
    good=dict(same_logical_before_update=logical_same,same_after_native_embedding_update=True,
              allocated_embedding_ids=ia,bank_rows_saved=original["bank_rows"].tolist(),
              slots_before=original_slots.tolist(),slots_after=restored_slots.tolist(),logical_keys=logical.tolist(),
              confidence_keys=original["conf_hash_map_keys"].tolist(),scale_keys=original["hash_scale_score_keys"].tolist(),
              wrong_geometry_rejected=geometry_failure,wrong_native_scale_rejected=wrong_scale_failure,
              altered_payload_rejected=corruption_failure,orphan_rejected=orphan_failure,empty_restore=True,
              geometry_file_sha256=checksum(base),sidecar_sha256=checksum(side),sidecar_bytes=side.stat().st_size,
              native_source_sha256=checksum(source),native_open3d=m.o3d.__version__,
              sidecar_script_sha256=checksum(Path(__file__).with_name("semantic_state_sidecar.py")))
    return good


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();os.environ["CUDA_VISIBLE_DEVICES"]=""
    a.out.mkdir(exist_ok=False)
    report=run(a.arm,a.out)
    with (a.out/"sidecar.json").open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,allow_nan=False);f.write("\n")
    print(json.dumps(report))

