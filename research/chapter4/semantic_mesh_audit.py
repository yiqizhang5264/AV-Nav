"""CPU ray cast into annotated HM3D glTF textures; diagnose zero-overlap masks."""
import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import struct

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation


class SemanticScene:
    def __init__(self,folder,scene):
        path=folder/(scene+".semantic.glb")
        with path.open("rb") as f:
            header=f.read(12)
            if header[:4]!=b"glTF":raise ValueError("Unexpected asset")
            size,kind=struct.unpack("<II",f.read(8));self.doc=json.loads(f.read(size))
            size,kind=struct.unpack("<II",f.read(8));self.bin=f.read(size)
        self.rays=o3d.t.geometry.RaycastingScene(nthreads=2)
        self.textures={};self.primitives={}
        label_file=folder/(scene+".semantic.txt")
        with label_file.open() as f:
            next(f);cols=list(csv.reader(f))
        self.names={int(r[0]):r[2] for r in cols}
        self.colors={int(r[1],16):int(r[0]) for r in cols}
        self.color_lut=np.full(1<<24,-1,dtype=np.int32)
        for c,i in self.colors.items():self.color_lut[c]=i
        d=self.doc
        for node in d["nodes"]:
            if any(k in node for k in ("matrix","scale","rotation","translation","children")):raise ValueError("Unsupported node transform")
            if "mesh" not in node:
                # HM3D contains named empty leaf nodes. They contribute no surfaces.
                if set(node) - {"name", "extras"}:
                    raise ValueError("Unsupported non-mesh scene node")
                continue
            for pr in d["meshes"][node["mesh"]]["primitives"]:
                xyz=self.array(pr["attributes"]["POSITION"])
                # hm3d_annotated_basis default stage is Z-up, +Y forward.
                verts=np.stack([xyz[:,0],xyz[:,2],-xyz[:,1]],axis=1).astype(np.float32)
                idx=self.array(pr["indices"]).astype(np.uint32).reshape(-1,3)
                gid=self.rays.add_triangles(o3d.core.Tensor(verts),o3d.core.Tensor(idx))
                texture=d["materials"][pr["material"]]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
                self.primitives[gid]=(idx,self.array(pr["attributes"]["TEXCOORD_0"]),d["textures"][texture]["source"])

    def array(self,index):
        a=self.doc["accessors"][index];b=self.doc["bufferViews"][a["bufferView"]]
        if "byteStride" in b:raise ValueError("Unsupported stride")
        n={"SCALAR":1,"VEC2":2,"VEC3":3}[a["type"]]
        dtype={5123:"<u2",5125:"<u4",5126:"<f4"}[a["componentType"]]
        return np.frombuffer(self.bin,dtype,count=a["count"]*n,offset=b.get("byteOffset",0)+a.get("byteOffset",0)).reshape(-1,n)

    def texture(self,idx):
        if idx not in self.textures:
            b=self.doc["bufferViews"][self.doc["images"][idx]["bufferView"]]
            raw=np.frombuffer(self.bin,"u1",count=b["byteLength"],offset=b.get("byteOffset",0))
            self.textures[idx]=cv2.imdecode(raw,cv2.IMREAD_COLOR)
        return self.textures[idx]

    def render(self,body,quat,relative_yaw):
        w,h=640,480;fx=w/(2*np.tan(np.deg2rad(79)/2))
        yy,xx=np.indices((h,w),dtype=np.float32)
        directions=np.stack(((xx+.5-w/2)/fx,-(yy+.5-h/2)/fx,-np.ones_like(yy)),axis=-1)
        orientation=Rotation.from_quat(quat)*Rotation.from_euler("y",relative_yaw,degrees=True)
        directions=orientation.apply(directions.reshape(-1,3)).reshape(h,w,3)
        origin=np.array(body)+[0,.88,0]
        rays=np.concatenate([np.broadcast_to(origin,(h,w,3)),directions],axis=2).astype(np.float32)
        res=self.rays.cast_rays(o3d.core.Tensor(rays),nthreads=2)
        depth=res["t_hit"].numpy();geo=res["geometry_ids"].numpy();face=res["primitive_ids"].numpy()
        edge=res["primitive_uvs"].numpy();out=np.full((h,w),-1,np.int32)
        for gid in np.unique(geo[np.isfinite(depth)]):
            mask=geo==gid;idx,uvs,tex_idx=self.primitives[int(gid)]
            bary=edge[mask]
            weight=np.column_stack([1-bary.sum(axis=1),bary])
            texcoords=(uvs[idx[face[mask]]]*weight[:,:,None]).sum(axis=1)
            tex=self.texture(tex_idx);th,tw=tex.shape[:2]
            u=(np.floor(texcoords[:,0]*tw).astype(int))%tw
            v=(np.floor(texcoords[:,1]*th).astype(int))%th
            b,g,r=tex[v,u].astype(np.int32).T
            out[mask]=self.color_lut[(r<<16)|(g<<8)|b]
        return depth,out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path);parser.add_argument("scene_root",type=Path);parser.add_argument("out",type=Path)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    rows=[json.loads(r) for r in (args.source/"outcomes.jsonl").read_bytes().splitlines()]
    proto=json.loads((args.source/"protocol.json").read_bytes())
    scene="GGBvSFddQgs"
    choices=[(4259,"stay"),(4259,"forward"),(4259,"right")]
    others=[(sum(ep["legal_pixels"].values()),r["row_index"],arm) for r in rows if r["scene"]==scene and
            r["row_index"]!=4259 and r["acquired"] for arm,ep in r["branches"].items() if ep["achieved"]]
    n,idx,arm=max(others);choices.insert(0,(idx,arm))
    out=[]
    for index,arm in choices:
        tr=next(r for r in rows if r["scene"]==scene and r["row_index"]==index)
        sample=next(r for r in proto["samples"] if r["row_sha256"]==tr["row_sha256"])
        if not out:
            geometry=SemanticScene((args.scene_root/sample["scene_path"]).parent,scene)
        with gzip.open(sample["source"],"rt") as f:
            ep=json.load(f)["episodes"][index]
        end=tr["branches"][arm]
        yaw=-30*tr["prefix"][-1]["right_turns"]+sum(30*((a==2)-(a==3)) for a in end["commands"])
        depth,semantic=geometry.render(end["body_world"],ep["start_rotation"],yaw)
        folder=args.source/(scene+"_"+str(index))
        with np.load(folder/(arm+".npz")) as z:ref=z["depth"];mask=z["predicted_mask"].astype(bool)
        good=(ref>0)&np.isfinite(ref)&np.isfinite(depth)
        error=np.abs(depth[good]-ref[good])
        idcounts=Counter(map(int,semantic[mask]))
        expected={int(k):v for k,v in end["legal_pixels"].items()}
        got={k:int(np.sum(semantic==k)) for k in expected}
        out.append(dict(row_index=index,arm=arm,scene=scene,category=tr["category"],expected_legal=expected,reconstructed_legal=got,
            reference_pixels=int((ref>0).sum()),finite_depth_compared=int(good.sum()),depth_error_med_m=float(np.median(error)),
            depth_within_5cm=float(np.mean(error<.05)),mask_pixels=int(mask.sum()),
            mask_instance_hist=[dict(instance=k,label=geometry.names.get(k,"unassigned"),pixels=n) for k,n in idcounts.most_common()]))
    with (args.out/"results.json").open("x") as f:json.dump(out,f,indent=2)
    print("completed",len(out),"poses, including independent positive calibration")


if __name__=="__main__":main()
