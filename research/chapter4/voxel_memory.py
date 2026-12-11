"""Bound temporary memory by splitting independent query points, preserving cube order."""
import hashlib
import inspect
import json
from pathlib import Path


EXPECTED="155adc88e717ccaec7e48c934a1b1749956bfe991b6d8e7b0d28c3934fd48880"


def query_slabs(original,state,indices,voxels,points,max_pairs,torch):
    width=max(1,max_pairs//max(1,len(indices)))
    if len(points)<=width:
        return original(state,indices,voxels,points)
    valid_parts=[]
    index_parts=[]
    for start in range(0,len(points),width):
        picked,valid=original(state,indices,voxels,points[start:start+width])
        index_parts.append(picked)
        valid_parts.append(valid)
    return torch.cat(index_parts),torch.cat(valid_parts)


def install(out,max_pairs=2**20):
    import torch
    from vlfm.mapping.openfusion.state import CFState
    original=CFState.find_buf_indices_from_coord
    path=Path(inspect.getfile(original))
    if hashlib.sha256(path.read_bytes()).hexdigest()!=EXPECTED:
        raise ValueError("Unrecognized deployed voxel lookup")
    count=0
    def query(state,indices,voxels,coordinates):
        nonlocal count
        picked,mask=query_slabs(original,state,indices,voxels,coordinates,max_pairs,torch)
        if count<3 and len(coordinates):
            # Deterministic, RNG-free check against the byte-pinned native operator,
            # including the original first matching cube for overlapping bounds.
            take=torch.arange(0,len(coordinates),max(1,len(coordinates)//97),device=coordinates.device)
            exact,valid=original(state,indices,voxels,coordinates[take])
            full=torch.zeros_like(mask,dtype=indices.dtype)
            full[mask]=picked
            if not torch.equal(mask[take],valid) or not torch.equal(full[take][valid],exact):
                raise RuntimeError("Source-coordinate or tie-breaking mismatch in slabbed lookup")
            with (out/"voxel_equivalence.jsonl").open("a") as f:
                f.write(json.dumps(dict(call=count, cubes=len(indices),queries=len(coordinates),sample=len(take),
                    exact_equal=True,source_sha256=EXPECTED,max_pairs=max_pairs))+"\n")
        count+=1
        return picked,mask
    CFState.find_buf_indices_from_coord=query
