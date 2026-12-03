"""Check whether the deployed CFState.save/load preserves the fields consumed by semantic queries."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
from build_episode_index import checksum


def require(value, message):
    if not value:
        raise ValueError(message)


def array_hash(value):
    a=np.ascontiguousarray(value)
    h=hashlib.sha256()
    h.update(a.dtype.str.encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def archive(path):
    with np.load(path, allow_pickle=False) as a:
        return {k:array_hash(a[k]) for k in a.files}


def audit(arm, out):
    launch=json.loads((arm/"launch.json").read_text())
    sel=json.loads((arm/"selected.json").read_text())
    root=Path(launch["policy_root"])
    source=root/"vlfm/mapping/openfusion/state.py"
    manifest=json.loads((root.parent/"source_manifest.json").read_text())
    require(checksum(source)==manifest["files"]["vlfm/mapping/openfusion/state.py"],"Deployment source differs")
    step,=[json.loads(l) for l in (arm/"gate.jsonl").read_text().splitlines() if json.loads(l).get("first_eligible")]
    require(launch["uid"]==sel["uid"] and launch["arm"]=="control" and not step["release"], "Expected an unmodified control")
    # Import the original method without writing Python caches next to immutable source.
    sys.dont_write_bytecode=True
    sys.path.append(str(Path(sel["package_origins"]["torch"]).parent.parent))
    spec=importlib.util.spec_from_file_location("audited_bmn_cfstate",source)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(Path(module.o3d.__file__).resolve()==Path(sel["package_origins"]["open3d"]).resolve(),"Open3D origin mismatch")
    def fresh():
        return module.CFState(np.eye(3),1000,5,.1,voxel_size=.05,block_resolution=2,block_count=8,dim=2,device="CPU:0")
    oc=module.o3c
    key=oc.Tensor([[0,0,0]],dtype=oc.int32)
    def set_semantics(s, val):
        ids,mask=s.world.hashmap().find(key)
        require(bool(mask[0].item()), "Test block must be active")
        slot=int(ids[0].item())
        s.emb_keys[slot]=val
        s.embedding_book[val]=module.torch.tensor([1.,float(val)])
        s.count[val]=val
        s.image_count=val
        for table,size in ((s.conf_hash_map,1),(s.hash_scale_score,3)):
            indices,_=table.activate(key)
            table.value_tensor()[int(indices[0].item())]=oc.Tensor([[float(val)]*size],oc.float32).reshape((size,))
    def semantics(s):
        ids,mask=s.world.hashmap().find(key)
        require(bool(mask[0].item()), "Missing restored block")
        indices=s.emb_keys[int(ids[0].item())].cpu().numpy()
        def lookup(table):
            ids,keep=table.find(key)
            return table.value_tensor()[int(ids[0].item())].numpy().tolist() if bool(keep[0].item()) else None
        return dict(block_embedding_indices=indices.tolist(),referenced_features=s.embedding_book[indices].numpy().tolist(),
                    referenced_counts=s.count[indices].numpy().tolist(),image_count=s.image_count,
                    confidence=lookup(s.conf_hash_map),scale_scores=lookup(s.hash_scale_score))
    s=fresh()
    indices,_=s.world.hashmap().activate(key)
    slot=int(indices[0].item())
    for name,width in (("weight",1),("tsdf",1),("color",3)):
        s.world.attribute(name)[slot]=oc.Tensor.ones((2,2,2,width),oc.float32)
    s.poses=[np.eye(4)]
    pre={}
    for label,value in (("A",1),("B",2)):
        set_semantics(s,value)
        pre[label]=semantics(s)
        s.save(str(out/(label+".npz")))
    files={label:archive(out/(label+".npz")) for label in ("A","B")}
    recovered={}
    for label in ("A","B"):
        s=fresh()
        s.load(str(out/(label+".npz")))
        recovered[label]=semantics(s)
    return dict(test_kind="Controlled serializer counterexample, synthetic one-block CFState on CPU. "
                          "Episode metadata selects the exact deployed implementation. No historical voxel data is supplied to this fixture.",
                uid=sel["uid"],gate_t=step["t"],archived_gate_sha256=checksum(arm/"gate.jsonl"),
                source_sha256=checksum(source),open3d_version=module.o3d.__version__,open3d_origin=module.o3d.__file__,
                script_sha256=checksum(Path(__file__)),state_before_save=pre,restored_in_fresh_instances=recovered,
                keys_and_typed_array_sha256=files,
                same_saved_payload=files["A"]==files["B"],semantics_differ_before_save=pre["A"]!=pre["B"],
                a_recovers_semantics=pre["A"]==recovered["A"],b_recovers_semantics=pre["B"]==recovered["B"],
                archive_sha256={k:checksum(out/(k+".npz")) for k in ("A","B")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("control_arm",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    a.out.mkdir(exist_ok=False)
    report=audit(a.control_arm,a.out)
    with (a.out/"mapper.json").open("x",encoding="utf8") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
    print({k:report[k] for k in ("same_saved_payload","semantics_differ_before_save","a_recovers_semantics","b_recovers_semantics")})

