"""Opt-in observer for one closed-loop episode on the audited v2 sources."""
import argparse
import ast
import hashlib
import importlib.abc
import importlib.machinery
import json
from pathlib import Path
import runpy
import sys
import zlib

import numpy as np


POLICY = "vlfm.policy.base_objectnav_policy"
CLOUD = "vlfm.mapping.object_point_cloud_map"
DIGESTS = {
    POLICY: "c2e2e89429adff7d9dff88646612b09a66606cde574fae798d9b31e24f3d7a0d",
    CLOUD: "28640b5c2193419cba994608d833a1f5e11d120c42642dd45d89edcf92e81066",
}
# Positive keys insert immediately before a source statement, negative keys after.
# A module with even a one-byte change is rejected before it executes.
SITES = {
    POLICY: {
        -259:"begin", -276:"lookup", 286:"blacklist_hit", 301:"attempt_limit",
        320:"near_limit", 291:"reset_done", 308:"reset_done", 327:"reset_done",
        486:"navigation", 510:"action", 598:"primary_raw", 604:"fallback_raw",
        -682:"filtered", 742:"comparison_reset", -742:"reset_done",
        -748:"mask", -797:"mask", 754:"association_empty", 771:"vqa", 809:"vqa",
        781:"offset_gate", 817:"offset_gate", 782:"write_pass", 818:"write_pass",
        819:"replacement_reset", -819:"reset_done", 626:"pointnav",
        648:"pointnav_stop", 650:"pointnav_network",
    },
    CLOUD: {46:"projection_empty", 71:"projection_too_near", -74:"append", -76:"append",
            133:"prune", 93:"reuse_near", 97:"reuse_far", 101:"new_best"},
}


class AddObservations(ast.NodeTransformer):
    def __init__(self, sites):
        self.sites = sites
        self.found = set()

    def visit(self, node):
        node = super().visit(node)
        if not isinstance(node, ast.stmt):
            return node
        items = []
        for sign in (1, -1):
            line = node.lineno * sign
            if sign < 0:
                items.append(node)
            if line not in self.sites:
                continue
            if line in self.found:
                raise ValueError(f"Ambiguous observer source line {line}")
            self.found.add(line)
            hook = ast.parse(f"_bmn_aa_observe({self.sites[line]!r}, self, locals())").body[0]
            for part in ast.walk(hook):
                ast.copy_location(part, node)
            items.append(hook)
        return items if len(items)>1 else node


def instrument(name, path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGESTS[name]:
        raise ValueError(f"Unexpected active source bytes: {name}: {path}")
    transform = AddObservations(SITES[name])
    tree = transform.visit(ast.parse(raw, filename=str(path)))
    if transform.found != SITES[name].keys():
        raise ValueError(f"Missing observer sites in {path}: {SITES[name].keys()-transform.found}")
    return compile(tree,str(path),"exec",dont_inherit=True)


def vec(x):
    return None if x is None else np.asarray(x,dtype=float).round(6).tolist()


class Recorder:
    def __init__(self, path, uid):
        path=Path(path)
        self.mask_dir=path.with_name(path.name+".masks")
        if self.mask_dir.exists():
            raise FileExistsError(self.mask_dir)
        self.mask_bytes=0
        self.stream = path.open("x",encoding="utf-8",buffering=1)
        self.uid = uid
        self.step = None
        self.expected = 0
        self.row_sources = np.empty(0,dtype=np.int64)
        self.last_source = None
        self.next_source = 0
        self.write(dict(schema=1,uid=uid,source_sha256=DIGESTS,
            units="Map XY is episodic; object projection Z includes camera height but excludes GPS body height. All distances in metres.",
            masks="zlib of np.packbits(mask>0) flattened C-order, big bit order; shape and binary digest in mask events",
            mask_budget_bytes=8*1024*1024))

    def write(self, payload):
        self.stream.write(json.dumps(payload,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n")

    def begin(self, policy):
        t = int(policy._num_steps)
        if self.step is not None or t != self.expected:
            raise ValueError(f"Observer saw unexpected step {t}, expected {self.expected}")
        self.expected += 1
        self.step = dict(t=t,mode_before=policy.mode,events=[])
        self.camera_index = -1
        self.detector_summary = []

    def finish(self, policy, values):
        s = self.step
        s.update(mode=policy.mode,action=int(values["action_numpy"]),goal_after=vec(values["goal"]),
                 floor=int(policy._cur_floor_index),xy=vec(values["robot_xy"]),
                 counter=int(policy.navigation_steps),attempts=int(policy._try_to_navigate_step))
        if self.detector_summary:
            s["detectors"]=self.detector_summary
        # Bound the whole diagnostic trajectory by reserving 4 KiB per completed
        # decision. Keep unusual large decision records outside in-window budgets
        # only if enough surplus from earlier short decisions remains.
        data = json.dumps(s,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode("utf-8")
        if self.stream.tell()+len(data)+1 > self.expected*4096+1024:
            raise RuntimeError("Rich log exceeded the predeclared cumulative budget")
        self.stream.write(data.decode("utf-8")+"\n")
        self.step=None

    def selected_source(self, state, context):
        cloud = state.clouds[context["target_class"]]
        if len(cloud) != len(self.row_sources):
            raise ValueError("Point-source lineage diverged at target selection")
        mask = np.all(cloud[:,:2] == state.last_target_coord,axis=1)
        trusted = cloud[:,-1] == 1
        if np.any(trusted):
            mask &= trusted
        if not np.any(mask):
            raise ValueError("New best point has no supporting rows")
        return dict(source_ids=np.unique(self.row_sources[mask]).tolist(),
                    z_range=vec([np.min(cloud[mask,2]),np.max(cloud[mask,2])]))

    def save_mask(self, mask):
        packed=np.packbits(mask>0,bitorder="big").tobytes()
        digest=hashlib.sha256(packed).hexdigest()
        filename=digest+".bin.z"
        path=self.mask_dir/filename
        if not path.is_file():
            compressed=zlib.compress(packed,level=1)
            if self.mask_bytes+len(compressed)>8*1024*1024:
                return dict(shape=list(mask.shape),binary_sha256=digest,file=None,reason="snapshot_budget")
            self.mask_dir.mkdir(exist_ok=True)
            with path.open("xb") as f:
                f.write(compressed)
            self.mask_bytes+=len(compressed)
        return dict(shape=list(mask.shape),binary_sha256=digest,file=filename)

    def call(self, marker, state, v):
        if marker=="begin":
            self.begin(state)
            return
        if self.step is None:
            return
        if marker=="action":
            self.finish(state,v)
            return
        e={"kind":marker}
        if marker in ("primary_raw","fallback_raw"):
            det=v["detections"]
            targets=set(v["target_classes"])
            hits=[i for i,p in enumerate(det.phrases) if p in targets]
            self.detector_summary.append(dict(stage=marker,model="YOLO" if marker=="primary_raw" and v["has_coco"] else "DINO",
                count=len(det.phrases),matching=len(hits),matches=[[str(det.phrases[i]),float(det.logits[i]),det.boxes[i].tolist()] for i in hits[:8]]))
            return
        if marker=="filtered":
            self.camera_index+=1
            self.step.setdefault("views",[]).append(dict(camera=self.camera_index,accepted_boxes=len(v["detections"].logits),
                camera_xyz=vec(v["tf_camera_to_episodic"][:3,3]),gps_body_height=float(state._observations_cache["robot_height"]),
                floor=int(state._cur_floor_index)))
            return
        if marker=="mask":
            self.next_source+=1
            self.current_source=self.next_source
            i=int(v["idx"])
            m=np.asarray(v["object_mask"])
            if "rgb" in v:
                view=self.step["views"][-1]
                if "rgb_sha256" not in view:
                    view["rgb_sha256"]=hashlib.sha256(np.ascontiguousarray(v["rgb"]).view(np.uint8)).hexdigest()
            e.update(source=self.current_source,camera=self.camera_index,index=i,label=str(v["detections"].phrases[i]),
                     score=float(v["detections"].logits[i]),bbox_px=vec(v["bbox_denorm"]),pixels=int(np.count_nonzero(m)),
                     mask=self.save_mask(m))
        elif marker in ("vqa","association_empty","offset_gate","write_pass","projection_empty","projection_too_near"):
            e["source"]=self.current_source
            if marker=="vqa":
                e["parsed"]=v["determine"]
                e["response_sha256"]=hashlib.sha256(v["answer"].encode()).hexdigest()
            if marker=="projection_too_near":
                e["closest_3d_m"]=float(v["dist"])
        elif marker=="append":
            chunk=v["global_cloud"]
            old=len(self.row_sources)
            if len(state.clouds[v["object_name"]])!=old+len(chunk):
                raise ValueError("Point-source lineage diverged on append")
            self.row_sources=np.concatenate((self.row_sources,np.full(len(chunk),self.current_source,dtype=np.int64)))
            e.update(source=self.current_source,before=old,after=len(self.row_sources),trusted=int(np.sum(chunk[:,-1]==1)),
                     xyz_min=vec(chunk[:,:3].min(axis=0)),xyz_max=vec(chunk[:,:3].max(axis=0)))
        elif marker=="prune":
            cloud=state.clouds[v["obj"]]
            if len(cloud)!=len(self.row_sources):
                raise ValueError("Point-source lineage diverged at pruning")
            drop=cloud[:,-1]==v["range_id"]
            ids,counts=np.unique(self.row_sources[drop],return_counts=True)
            e.update(before=len(cloud),removed=list(zip(ids.tolist(),counts.tolist())))
            self.row_sources=self.row_sources[~drop]
            e["after"]=len(self.row_sources)
        elif marker in ("comparison_reset","replacement_reset","blacklist_hit","attempt_limit","near_limit"):
            e.update(before=len(self.row_sources),counter=int(state.navigation_steps),attempts=int(state._try_to_navigate_step),
                     best=self.last_source,goal=vec(v.get("g")))
        elif marker=="reset_done":
            if state._object_map.clouds:
                raise ValueError("Unexpected data after class-map reset")
            self.row_sources=np.empty(0,dtype=np.int64)
            self.last_source=None
        elif marker in ("new_best","reuse_near","reuse_far"):
            if marker=="new_best":
                self.last_source=self.selected_source(state,v)
            e.update(xy=vec(state.last_target_coord),proposed_xy=vec(v["closest_point_2d"]),origin=self.last_source)
        elif marker=="lookup":
            e.update(goal=vec(v["goal"]),source=self.last_source if v["goal"] is not None else None,
                     class_points=len(self.row_sources),floor=int(state._cur_floor_index))
        elif marker=="navigation":
            e.update(goal=vec(v["goal"]),rho=float(v["cur_dis_to_goal"]),bearing=float(v["theta"]))
        elif marker=="pointnav":
            e.update(goal=vec(v["goal"]),allow_stop=bool(v["stop"]))
        elif marker=="pointnav_network":
            e["action"]=int(v["action"].item())
        self.step["events"].append(e)


class ObserveImports(importlib.abc.MetaPathFinder,importlib.abc.Loader):
    def __init__(self, recorder):
        self.recorder=recorder

    def find_spec(self, fullname, path, target=None):
        if fullname not in DIGESTS:
            return None
        spec=importlib.machinery.PathFinder.find_spec(fullname,path,target)
        if spec is None or not spec.origin:
            raise ImportError(f"No source for {fullname}")
        spec.loader=self
        return spec

    def create_module(self,spec):
        return None

    def exec_module(self,module):
        code=instrument(module.__name__,module.__spec__.origin)
        module._bmn_aa_observe=self.recorder.call
        exec(code,module.__dict__)


def install(output,episode_uid):
    if set(DIGESTS).intersection(sys.modules):
        raise RuntimeError("Install the diagnostic observer before loading the policy or point-cloud modules")
    recorder=Recorder(output,episode_uid)
    sys.meta_path.insert(0,ObserveImports(recorder))
    return recorder


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--uid",required=True)
    p.add_argument("entry",type=Path)
    p.add_argument("arguments",nargs=argparse.REMAINDER)
    a=p.parse_args()
    install(a.output,a.uid)
    entry=a.entry.resolve()
    sys.path[0]=str(entry.parent)
    sys.argv=[str(entry),*a.arguments]
    runpy.run_path(str(entry),run_name="__main__")


if __name__=="__main__":
    main()
