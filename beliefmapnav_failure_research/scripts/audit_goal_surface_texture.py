"""CPU ray queries against HM3D annotated semantic glTF surfaces for the two frozen sentinels."""
from collections import Counter, OrderedDict
import csv
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np


def world_xz(episode,xy):
    _,y,_,w = episode["start_rotation"]
    a = 2*math.atan2(y,w)
    u,v = -xy[1],-xy[0]
    start = episode["start_position"]
    return [start[0]+math.cos(a)*u+math.sin(a)*v,start[2]-math.sin(a)*u+math.cos(a)*v]


def vertex_frame(world):
    x,y,z = world
    return np.array([x,-z,y],dtype=np.float64)


class Surface:
    def __init__(self, mesh, config):
        config_bytes = Path(config).read_bytes()
        self.config_sha256 = hashlib.sha256(config_bytes).hexdigest()
        settings = json.loads(config_bytes)["stages"]["default_attributes"]
        if (settings["up"], settings["front"], settings["origin"],settings["has_semantic_textures"]) != (
                [0,0,1],[0,1,0],[0,0,0],True):
            raise ValueError("Unexpected HM3D stage transform or semantics representation")
        with mesh.open("rb") as stream:
            magic,version,length = struct.unpack("<4sII",stream.read(12))
            n,tag = struct.unpack("<I4s",stream.read(8))
            if (magic,version,tag) != (b"glTF",2,b"JSON") or length != mesh.stat().st_size:
                raise ValueError("Unexpected semantic GLB")
            self.spec = json.loads(stream.read(n))
            n,tag = struct.unpack("<I4s",stream.read(8))
            self.data = stream.read(n)
            if tag != b"BIN\0" or len(self.data)!=n:
                raise ValueError("Missing binary GLB chunk")
        doc = self.spec
        scene = doc["scenes"][doc.get("scene",0)]
        if len(scene["nodes"]) != len(doc["nodes"]) or any(set(node) - {"mesh","name"} for node in doc["nodes"]):
            raise ValueError("Unsupported semantic GLB node transform")
        self.primitives = []
        for i in scene["nodes"]:
            for p in doc["meshes"][doc["nodes"][i]["mesh"]]["primitives"]:
                if p.get("mode",4)!=4:
                    raise ValueError("Expected indexed triangles")
                p0 = p["attributes"]["POSITION"]
                mat = doc["materials"][p["material"]]["pbrMetallicRoughness"]["baseColorTexture"]
                texture = doc["textures"][mat["index"]]
                if mat.get("texCoord",0)!=0 or "extensions" in mat:
                    raise ValueError("Unsupported UV transform")
                sample = doc["samplers"][texture["sampler"]]
                if sample.get("wrapS",10497)!=10497 or sample.get("wrapT",10497)!=10497:
                    raise ValueError("Unsupported nonrepeat texture")
                self.primitives.append((p0,p["indices"],p["attributes"]["TEXCOORD_0"],texture["source"],
                                        np.array(doc["accessors"][p0]["min"]),np.array(doc["accessors"][p0]["max"])))
        self.labels = {}
        palette = mesh.with_suffix(".txt")
        self.palette_sha256 = hashlib.sha256(palette.read_bytes()).hexdigest()
        with palette.open(encoding="utf-8-sig",newline="") as stream:
            if "HM3D Semantic Annotations" not in next(stream):
                raise ValueError("Unknown instance palette")
            for label,colour,category,_ in csv.reader(stream,skipinitialspace=True):
                self.labels[colour.upper()] = (int(label),category)
        self.images = OrderedDict()
        self.sha256 = hashlib.sha256(mesh.read_bytes()).hexdigest()

    def accessor(self,i):
        acc = self.spec["accessors"][i]
        v = self.spec["bufferViews"][acc["bufferView"]]
        dtype = {5126:"<f4",5123:"<u2",5125:"<u4"}[acc["componentType"]]
        dims = {"VEC3":3,"VEC2":2,"SCALAR":1}[acc["type"]]
        if v["buffer"]!=0 or "byteStride" in v or "sparse" in acc:
            raise ValueError("Unsupported strided or sparse accessor")
        return np.frombuffer(self.data,dtype=dtype,count=acc["count"]*dims,
                offset=v.get("byteOffset",0)+acc.get("byteOffset",0)).reshape(-1,dims)

    def patch(self,image,uv):
        if image not in self.images:
            import cv2
            obj = self.spec["images"][image]
            view = self.spec["bufferViews"][obj["bufferView"]]
            raw = np.frombuffer(self.data,np.uint8,count=view["byteLength"],offset=view.get("byteOffset",0))
            arr = cv2.imdecode(raw,cv2.IMREAD_COLOR)
            if arr is None:
                raise ValueError("Invalid semantic texture")
            if len(self.images)>=2:
                self.images.popitem(last=False)
            self.images[image] = arr
        img = self.images[image]
        self.images.move_to_end(image)
        h,w = img.shape[:2]
        x,y = np.floor(np.mod(uv,1.) * [w,h]).astype(int)
        patch = img[np.ix_(np.arange(y-1,y+2)%h,np.arange(x-1,x+2)%w)][:,:,::-1]
        colours = sorted({"%02X%02X%02X"%tuple(p) for p in patch.reshape(-1,3)})
        return [(c,*self.labels.get(c,(None,None))) for c in colours]

    def query(self,camera_world,point_world):
        origin,point = vertex_frame(camera_world),vertex_frame(point_world)
        vector = point-origin
        length = np.linalg.norm(vector)
        if length < .01:
            raise ValueError("Camera and target point coincide")
        direction = vector/length
        end = origin+direction*(length+.01)
        ray_lo,ray_hi = np.minimum(origin,end)-1e-7,np.maximum(origin,end)+1e-7
        hits = []
        for pi,(p0,ix,uv,image,mn,mx) in enumerate(self.primitives):
            if np.any(mx < ray_lo) or np.any(mn > ray_hi):
                continue
            points,indices = self.accessor(p0),self.accessor(ix).reshape(-1,3)
            tris = points[indices]
            subset = np.flatnonzero(np.all(tris.min(axis=1)<=ray_hi,axis=1) & np.all(tris.max(axis=1)>=ray_lo,axis=1))
            if not len(subset):
                continue
            tri = tris[subset].astype(np.float64)
            e1,e2 = tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]
            h = np.cross(np.broadcast_to(direction,e2.shape),e2)
            det = np.sum(e1*h,axis=1)
            inv = np.divide(1.,det,out=np.zeros_like(det),where=np.abs(det)>1e-12)
            diff = origin-tri[:,0]
            u = inv*np.sum(diff*h,axis=1)
            q = np.cross(diff,e1)
            v = inv*(q@direction)
            z = inv*np.sum(e2*q,axis=1)
            inside = (np.abs(det)>1e-12)&(u>=-1e-7)&(v>=-1e-7)&(u+v<=1+1e-7)&(z>1e-5)&(z<=length+.01)
            for j in np.flatnonzero(inside):
                tri_id = int(subset[j])
                tex_coords = self.accessor(uv)[indices[tri_id]]
                coord = np.array([1-u[j]-v[j],u[j],v[j]])@tex_coords
                hits.append((float(z[j]),pi,tri_id,image,coord))
        hits.sort(key=lambda item:item[0])
        if not hits:
            return {"assigned_id":None,"reason":"no_surface_to_target_plus_1cm"}
        nearest = hits[0][0]
        result = dict(assigned_id=None,camera_to_point_m=float(length),nearest_surface_m=nearest,
                      residual_m=float(abs(nearest-length)),tested_surface_patches=[])
        for dist,pi,tri_id,image,uv in hits:
            if dist-nearest > .01:
                break
            result["tested_surface_patches"].append(dict(range_m=dist,primitive=pi,triangle=tri_id,
                    uv=list(uv),image=image,colour_id_category=self.patch(image,uv)))
        ids = {c[1] for hit in result["tested_surface_patches"] for c in hit["colour_id_category"]}
        if result["residual_m"]>.01:
            result["reason"]="first_surface_outside_1cm_depth_tolerance"
        elif len(ids)!=1 or None in ids:
            result["reason"]="mixed_or_unmapped_texture_in_nearest_surface_neighbourhood"
        else:
            result["assigned_id"]=ids.pop()
            result["reason"]="consistent_3x3_texels_on_all_nearest_surfaces_within_1cm"
        return result


def ray_for_selected(surf, selected, rows, t):
    lookup, = [e for e in rows[t]["events"] if e["kind"]=="lookup"]
    origin = lookup["source"]
    if not origin or len(origin["source_ids"])!=1 or origin["z_range"][0]!=origin["z_range"][1]:
        return {"assigned_id":None,"reason":"ambiguous_point_height_source_or_absent"}
    sid, = origin["source_ids"]
    sources = [(r,e) for r in rows[:t+1] for e in r["events"] if e["kind"]=="mask" and e["source"]==sid]
    if len(sources)!=1:
        raise ValueError("Invalid original mask lineage")
    row,mask = sources[0]
    view = row["views"][mask["camera"]]
    ep = {"start_position":selected["start_position"],"start_rotation":selected["start_rotation"]}
    robot_y = ep["start_position"][1]+view["gps_body_height"]
    cx,cz = world_xz(ep,view["camera_xyz"][:2])
    px,pz = world_xz(ep,lookup["goal"])
    camera = [cx,robot_y+view["camera_xyz"][2],cz]
    pt = [px,robot_y+origin["z_range"][0],pz]
    result = surf.query(camera,pt)
    result.update(source_id=sid,source_step=row["t"],camera_world=camera,estimated_point_world=pt,
                  rgb_sha256=view.get("rgb_sha256"),mask_sha256=mask["mask"]["binary_sha256"])
    return result


def read_rows(path, n):
    with path.open(encoding="utf-8") as stream:
        header = json.loads(next(stream))
        rows = [json.loads(next(stream)) for _ in range(n)]
    if [row["t"] for row in rows] != list(range(n)):
        raise ValueError("Discontinuous source trace")
    return header["uid"],rows


def summarize_hits(points,legal_ids):
    cross = Counter()
    reasons = Counter()
    phase_counts = Counter()
    for row in points:
        if not (set(row["labels"]) & {"spatial_hit","first_eligible"}):
            continue
        raw = row["result"]["assigned_id"]
        ident = "unknown" if raw is None else str(raw)
        phase_counts[(row["relative_to_first_eligible"],ident,row["protocol_stop_legal"])] += 1
        cross[ident,row["protocol_stop_legal"]] += 1
        if raw is None:
            reasons[row["result"]["reason"]] += 1
    return {"events":sum(cross.values()),"event_counts":[dict(assigned_id=k[0],confirmed_goal=None if k[0]=="unknown" else k[0] in legal_ids,
                protocol_stop_legal=k[1],count=v) for k,v in sorted(cross.items())],
            "by_phase":[dict(phase=k[0],assigned_id=k[1],protocol_stop_legal=k[2],count=v)
                            for k,v in sorted(phase_counts.items())],"unknown_reasons":dict(reasons),
            "unit":"Spatial hits on one existing trajectory. Repeated hits and reused source rows can be correlated."}


def calibrated_bxs_surface(root):
    old = root/"experiments/aa_wave1_20261203_01"
    prior_scene = json.loads((old/"semantic83.json").read_text())
    navmesh = Path(prior_scene["mesh"])
    if navmesh.name!="bxsVRursffK.basis.navmesh" or prior_scene["uid"]!="bxsVRursffK:83":
        raise ValueError("Incorrect calibrated scene asset")
    mesh = navmesh.with_name("bxsVRursffK.semantic.glb")
    surf = Surface(mesh,mesh.parents[2]/"hm3d_annotated_basis.scene_dataset_config.json")
    if surf.palette_sha256 != prior_scene["table_sha256"]:
        raise ValueError("Scene palette differs from fixture used for calibrated source pixels")
    calibration = []
    for eid in (83,56):
        prev = old/"paired_02"/f"ep{eid}_L"
        ref = json.loads((old/f"point{eid}.json").read_text())
        sel = json.loads((prev/"selected.json").read_text())
        t = ref["cancel_step"]
        base_uid,base_rows = read_rows(prev/"observer.jsonl",t+1)
        if ref["reasons"] or not ref["legal_instance"] or base_uid!=ref["uid"] or base_uid!=sel["uid"]:
            raise ValueError("Uncertified reference point")
        hit = ray_for_selected(surf,sel,base_rows,t)
        start,end = np.array(hit["camera_world"]),np.array(hit["estimated_point_world"])
        short = end - (end-start)/np.linalg.norm(end-start)*.05
        negative = surf.query(start,short)
        ok = (hit["assigned_id"] == ref["semantic_id"] and hit["mask_sha256"] == ref["mask_sha256"] and
              hit["rgb_sha256"] == ref["source_rgb_sha256"] and negative["assigned_id"] is None)
        calibration.append(dict(uid=base_uid,t=t,reference_id=ref["semantic_id"],agrees=ok,result=hit,
                                five_cm_before_surface=negative))
    return surf,calibration


def run(root,arm,geometry,all_hits=False):
    data = json.loads(geometry.read_text())
    selected = json.loads((arm/"selected.json").read_text())
    uid,rows = read_rows(arm/"observer.jsonl",data["steps"])
    if (uid not in {"bxsVRursffK:83","bxsVRursffK:56"} or selected["category"]!="toilet" or
            Path(selected["scene_id"]).name!="bxsVRursffK.basis.glb" or uid!=selected["uid"] or uid!=data["uid"] or
            hashlib.sha256(bytes(r["action"] for r in rows)).hexdigest()!=data["actions_sha256"]):
        raise ValueError("Geometry report and observed arm differ")
    surf,calibration = calibrated_bxs_surface(root)
    passed = all(x["agrees"] for x in calibration)
    first = data["first_eligible"]
    nxt = next((c["t"] for c in data["checkpoints"] if first is not None and c["t"]>first and "spatial_hit" in c["labels"]),None)
    selected_points = []
    for c in data["checkpoints"]:
        if (set(c["labels"]) & {"insert","first_eligible","terminal"} or c["t"]==nxt or
                (all_hits and "spatial_hit" in c["labels"])):
            hit = ray_for_selected(surf,selected,rows,c["t"]) if passed else {"assigned_id":None,"reason":"calibration_failed"}
            phase = "no_eligible_event" if first is None else ("before" if c["t"]<first else "first" if c["t"]==first else "after")
            selected_points.append(dict(t=c["t"],labels=c["labels"],first_rehit=c["t"]==nxt,
                                        relative_to_first_eligible=phase,protocol_stop_legal=c["hypothetical_stop_legal"],result=hit))
    counts = summarize_hits(selected_points,set(data["legal_instances"])) if all_hits else None
    return dict(uid=uid,arm=data["arm"],geometry_sha256=hashlib.sha256(geometry.read_bytes()).hexdigest(),
                mesh_sha256=surf.sha256,palette_sha256=surf.palette_sha256,scene_config_sha256=surf.config_sha256,
                calibration=calibration,passed=passed,all_hits=all_hits,hit_summary=counts,checks=selected_points,
                scope="CPU ray-to-mesh label for a single-source 3D estimate using the first visible annotated surface and semantic texture. "
                      "Agreement on both previously calibrated source pixels is required. This is independent of whether STOP is legal.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","arm","geometry","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--all-hits",action="store_true",help="Also audit every spatial hit on the supplied fixed trajectory.")
    a=p.parse_args()
    report = run(a.root,a.arm,a.geometry,a.all_hits)
    with a.output.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps({"passed":report["passed"],"calibration":[(c["uid"],c["result"]["assigned_id"],c["result"].get("residual_m")) for c in report["calibration"]],
                      "selected":[(c["t"],c["result"]["assigned_id"],c["result"].get("residual_m")) for c in report["checks"]]}))
