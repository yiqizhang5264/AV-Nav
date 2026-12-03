"""Losslessly transfer deployed CFState semantic data onto the matching loaded voxel geometry."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from closed_loop_prefix import _active, _tensor_rows, array_digest


TABLES = (("conf_hash_map", 1), ("hash_scale_score", 3))
COUNTERS = ("image_count", "compute_count", "agent_height")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def blocks(table):
    if table.size() == 0:
        return np.empty(0,dtype=np.int64), np.empty((0,3), dtype=np.int32)
    return _active(table)


def validate_boundary(state):
    check(not any(len(getattr(state,k)) for k in ("rgb_buffer","depth_buffer","poses_buffer")),
          "Capture or restore at a drained integration boundary")
    check(state.embedding_book.ndim==2 and state.count.shape==(state.embedding_book.shape[0],)
          and state.emb_keys.shape[1]==state.scales, "Invalid CFState embeddings")


def config(state):
    fields = ("voxel_size","block_resolution","scales","dim","depth_scale","depth_min","depth_max",
              "semantic_gain_weight","explore_gain_weight","img_size","scale_number")
    return {k:np.asarray(getattr(state,k)).tolist() for k in fields}


def geometry_digest(state, slots, keys):
    h=hashlib.sha256()
    def add(a):
        h.update(bytes.fromhex(array_digest(a)))
    add(keys)
    add(np.asarray(state.intrinsic_np))
    # Native BaseState.load converts individual 4x4 poses to Python lists.
    # Include the numerical history here, and restore each element type below.
    add(np.asarray(state.poses,dtype=np.float64))
    if len(slots):
        # VoxelBlockGrid.load can replace the native voxel size while the
        # separately constructed CFState still exposes its old config values.
        import open3d.core as oc
        sample=oc.Tensor(slots[:1].astype(np.int32),device=state.device)
        metric_coords,_=state.world.voxel_coordinates_and_flattened_indices(sample)
        add(metric_coords.cpu().numpy())
    for i in range(0,len(slots),32):
        for name in ("tsdf","weight","color"):
            add(_tensor_rows(state.world.attribute(name),slots[i:i+32]))
    return h.hexdigest()


def scalar_value(v):
    if type(v) in (int,float):
        return [type(v).__name__,v]
    if isinstance(v,np.generic) and v.dtype.kind in "fiu":
        return [v.dtype.str,v.item()]
    raise TypeError(f"Unsupported integration scalar {type(v).__name__}")


def decode_scalar(tag,raw):
    if tag=="int":
        return int(raw)
    if tag=="float":
        return float(raw)
    dtype=np.dtype(tag)
    check(dtype.kind in "fiu","Invalid integration scalar dtype")
    return dtype.type(raw)


def sparse_rows(bank,counts):
    # The deployed allocator tests every bank row, including unreferenced ones.
    # Preserve negative zero, unreferenced features and count-only rows.
    ids=[]
    for i in range(0,len(counts),2048):
        b=np.ascontiguousarray(bank[i:i+2048])
        c=np.ascontiguousarray(counts[i:i+2048])
        live=np.any(b.view(np.uint8).reshape(len(b),-1)!=0,axis=1)
        live |= np.any(c.view(np.uint8).reshape(len(c),-1)!=0,axis=1)
        ids.append(i+np.flatnonzero(live))
    return np.concatenate(ids) if ids else np.empty(0,dtype=np.int64)


def cpu(tensor):
    return tensor.detach().cpu().numpy()


def table_contents(table, width):
    slots,keys=blocks(table)
    values=_tensor_rows(table.value_tensor(),slots) if len(slots) else np.empty((0,width),np.float32)
    check(keys.dtype==np.int32 and values.dtype==np.float32 and values.shape==(len(keys),width),
          "Unsupported native semantic table")
    return keys,values


def pack(state):
    validate_boundary(state)
    slots,keys=blocks(state.world.hashmap())
    emb=cpu(state.emb_keys)
    check(emb.dtype==np.int64 and (not len(slots) or max(slots)<len(emb)), "Unaddressable block features")
    idle=np.ones(len(emb),dtype=bool)
    idle[slots]=False
    check(not np.any(emb[idle]), "Nonzero inactive associations can affect torch.unique(self.emb_keys)")
    bank,counts=cpu(state.embedding_book),cpu(state.count)
    ids=sparse_rows(bank,counts)
    selected=emb[slots].copy()
    check(not np.any(selected<0) and not np.any(selected>=len(bank)), "Feature index outside bank")
    meta=dict(schema=1,config=config(state),geometry_sha256=geometry_digest(state,slots,keys),
              bank_shape=list(bank.shape),bank_dtype=bank.dtype.str,count_dtype=counts.dtype.str,
              associations_capacity=len(emb),
              counters={k:scalar_value(getattr(state,k)) for k in COUNTERS if hasattr(state,k)},
              poses=[])
    payload=dict(keys=keys,indices=selected,bank_rows=ids,features=bank[ids].copy(),counts=counts[ids].copy())
    for p in state.poses:
        a=np.asarray(p)
        check(a.shape==(4,4) and a.dtype.kind in "fiu" and isinstance(p,(list,np.ndarray)),
              "Expected 4x4 numerical pose matrices")
        meta["poses"].append("list" if isinstance(p,list) else a.dtype.str)
    for name,width in TABLES:
        payload[name+"_keys"],payload[name+"_values"]=table_contents(getattr(state,name),width)
    meta["arrays"]={k:array_digest(v) for k,v in payload.items()}
    payload["meta"]=np.asarray(json.dumps(meta,sort_keys=True,allow_nan=False))
    return payload


def save_sidecar(state,path):
    """The native base world/intrinsics/pose archive is managed by the caller."""
    payload=pack(state)
    target=Path(path)
    # Complete the archive before exposing it. A hard link in the same
    # directory publishes atomically and refuses to replace an existing result.
    with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as tmp:
        partial=Path(tmp.name)
    try:
        with partial.open("wb") as f:
            np.savez_compressed(f,**payload)
        os.link(partial,target)
    finally:
        partial.unlink()



def new_table(state,keys,values,width):
    import open3d.core as oc
    check(keys.dtype==np.int32 and keys.shape==(len(values),3) and values.dtype==np.float32
          and values.shape==(len(keys),width), "Invalid semantic table shape or dtype")
    table=oc.HashMap(max(1,len(keys),state.block_count*1000),oc.int32,oc.SizeVector([3]),
                     oc.float32,oc.SizeVector([width]),device=state.device)
    if len(keys):
        _,ok=table.insert(oc.Tensor(keys,device=state.device),oc.Tensor(values,device=state.device))
        check(ok.cpu().numpy().all(), "Duplicate semantic table keys")
    return table


def restore_sidecar(state,path):
    """Restore into a newly allocated CFState after loading its base archive, or matching empty geometry."""
    import torch
    validate_boundary(state)
    with np.load(path,allow_pickle=False) as src:
        meta=json.loads(src["meta"].item())
        arrays={k:src[k] for k in src.files if k!="meta"}
    check(meta["schema"]==1 and meta["config"]==config(state),"Incompatible CFState configuration")
    check(meta["arrays"]=={k:array_digest(v) for k,v in arrays.items()},"Sidecar payload checksum mismatch")
    slots,keys=blocks(state.world.hashmap())
    check(np.array_equal(keys,arrays["keys"]) and geometry_digest(state,slots,keys)==meta["geometry_sha256"],
          "Base geometry, intrinsics or pose history mismatch")
    bank,counts=state.embedding_book,state.count
    shape=tuple(meta["bank_shape"])
    indices,ids=arrays["indices"],arrays["bank_rows"]
    check(tuple(bank.shape)==shape and arrays["features"].shape==(len(ids),shape[1])
          and arrays["counts"].shape==(len(ids),) and arrays["features"].dtype.str==meta["bank_dtype"]==cpu(bank).dtype.str
          and arrays["counts"].dtype.str==meta["count_dtype"]==cpu(counts).dtype.str,
          "Feature bank shape or dtype mismatch")
    check(ids.dtype==np.int64 and ids.ndim==1 and not np.any(ids<0) and not np.any(ids>=shape[0])
          and np.all(ids[1:]>ids[:-1]) and indices.dtype==np.int64 and indices.shape==(len(keys),state.scales)
          and not np.any(indices<0) and not np.any(indices>=shape[0]), "Invalid feature IDs")
    capacity=max(meta["associations_capacity"],int(state.world.hashmap().capacity()))
    assoc=state.emb_keys.new_zeros((capacity,state.scales))
    bank_new=torch.zeros_like(bank)
    counts_new=torch.zeros_like(counts)
    if len(slots):
        assoc[torch.as_tensor(slots.astype(np.int64),device=assoc.device)]=torch.as_tensor(indices,device=assoc.device)
    if len(ids):
        bank_new[torch.as_tensor(ids,device=bank.device)]=torch.as_tensor(arrays["features"],device=bank.device)
        counts_new[torch.as_tensor(ids,device=counts.device)]=torch.as_tensor(arrays["counts"],device=counts.device)
    tables={name:new_table(state,arrays[name+"_keys"],arrays[name+"_values"],width) for name,width in TABLES}
    check(set(meta["counters"])<=set(COUNTERS),"Unknown counter")
    scalars={k:decode_scalar(*v) for k,v in meta["counters"].items()}
    check(len(meta["poses"])==len(state.poses), "Pose history length mismatch")
    poses=[np.asarray(v).tolist() if tag=="list" else np.asarray(v,dtype=tag)
           for tag,v in zip(meta["poses"],state.poses)]
    # Only assign after every archive and mapping check has passed.
    state.emb_keys,state.embedding_book,state.count=assoc,bank_new,counts_new
    for name,table in tables.items():
        setattr(state,name,table)
    for name in COUNTERS:
        if name in scalars:
            setattr(state,name,scalars[name])
        elif hasattr(state,name):
            delattr(state,name)
    state.poses=poses

