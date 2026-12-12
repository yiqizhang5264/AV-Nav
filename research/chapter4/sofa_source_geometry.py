"""CPU geometry audit of the t17 measured sofa cue and the t20 camera in pilot 008."""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import struct

import numpy as np
from scipy.spatial.transform import Rotation
import yaml


def read(p):
    return json.loads(p.read_text())


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def mesh_boxes(mesh, colors, color_margin):
    with mesh.open("rb") as f:
        magic,version,_=struct.unpack("<4sII",f.read(12))
        size,kind=struct.unpack("<II",f.read(8))
        if (magic,version,kind)!=(b"glTF",2,0x4e4f534a):
            raise ValueError("Unexpected semantic GLB")
        g=json.loads(f.read(size))
        size,kind=struct.unpack("<II",f.read(8))
        if kind!=0x004e4942:
            raise ValueError("Expected inline binary data")
        buf=f.read(size)
    if not all(set(n)=={"name","mesh"} for n in g["nodes"]) or {n["mesh"] for n in g["nodes"]}!=set(range(len(g["meshes"]))):
        raise ValueError("This scene requires another node transform")

    def array(i):
        a=g["accessors"][i];v=g["bufferViews"][a["bufferView"]]
        ct={"VEC3":3,"VEC4":4,"SCALAR":1}[a["type"]]
        dtype=np.dtype({5121:"u1",5123:"<u2",5125:"<u4",5126:"<f4"}[a["componentType"]])
        return np.ndarray((a["count"],ct),dtype=dtype,buffer=buf,
                          offset=v.get("byteOffset",0)+a.get("byteOffset",0),
                          strides=(v.get("byteStride",ct*dtype.itemsize),dtype.itemsize))

    clouds={k:[] for k in colors}
    faces={k:0 for k in colors}
    for mesh_data in g["meshes"]:
        for p in mesh_data["primitives"]:
            a=p["attributes"]
            color=g["accessors"][a["COLOR_0"]]
            if p.get("mode",4)!=4 or not color["normalized"] or color["componentType"]!=5123:
                raise ValueError("Unrecognized face or colour form")
            c=array(a["COLOR_0"])[:,:3].astype(np.float64)/65535
            srgb=np.rint(255*np.where(c<=.0031308,12.92*c,1.055*c**(1/2.4)-.055)).astype(np.int32)
            for key,rgb in colors.items():
                chosen=np.all(np.abs(srgb-rgb)<=color_margin,axis=1)
                if np.any(chosen):
                    triangles=array(p["indices"]).reshape(-1,3)
                    affected=triangles[np.any(chosen[triangles],axis=1)]
                    if len(affected):
                        xyz=array(a["POSITION"])[np.unique(affected)]
                        clouds[key].append(xyz[:,[0,2,1]]*np.array([1.,1.,-1.]))
                        faces[key]+=len(affected)
    result={}
    for key,pieces in clouds.items():
        v=np.concatenate(pieces)
        result[key]=dict(min=v.min(0).tolist(),max=v.max(0).tolist(),incident_faces=faces[key])
    return result


def project_bounds(box,eye,rot,f,margin,predicted):
    lo=np.asarray(box["min"])-margin;hi=np.asarray(box["max"])+margin
    corners=np.asarray(list(itertools.product(*zip(lo,hi))))
    local=(corners-eye)@rot;z=-local[:,2]
    dist=float(np.linalg.norm(np.maximum(0,np.maximum(lo-eye,eye-hi))))
    ans=dict(world_distance_lower_m=dist,optical_depth_m=[float(z.min()),float(z.max())],
             box_projection_px=None,disjoint_from_t17_detection=None)
    if z.max()<=0:
        ans["camera_plane"]="entirely_behind"
        ans["disjoint_from_t17_detection"]=True if predicted is not None else None
    elif z.min()>0:
        u=320+f*local[:,0]/z;v=240-f*local[:,1]/z
        ans["camera_plane"]="entirely_in_front"
        projected=[float(u.min()),float(v.min()),float(u.max()),float(v.max())]
        ans["box_projection_px"]=projected
        if predicted is not None:
            x1,y1,x2,y2=predicted
            ans["disjoint_from_t17_detection"]=bool(projected[2]<x1-1 or projected[0]>x2+1
                                                      or projected[3]<y1-1 or projected[1]>y2+1)
    else:
        ans["camera_plane"]="crosses_camera_plane"
    return ans


def run(study,manifest,out):
    pair_path=study/"008/comparison.json"
    pair=read(pair_path)
    if pair["status"]!="bound" or pair["uid"]!="hm3dv1/train/u9rPN5cHWBg/13456":
        raise ValueError("Wrong paired episode")
    rec_path=Path(pair["candidate"]);rec=read(rec_path);d=Path(rec["record"])
    if sha(rec_path)!=pair["candidate_sha"] or sha(d/"prefix.jsonl")!=rec["prefix_sha"] or sha(d/"ch4_surface_memory.jsonl")!=rec["trace_sha"]:
        raise ValueError("Pilot trace changed")
    ident=read(d/"identity.json");sel=read(d/"selected_live.json")
    shard=Path(ident["shard"])
    if sha(shard)!=ident["shard_sha256"]:
        raise ValueError("Source dataset changed")
    with gzip.open(shard,"rt") as stream:
        dataset=json.load(stream)
    ep=dataset["episodes"][ident["row_index"]]
    canonical=lambda item:hashlib.sha256(json.dumps(item,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
    goals=dataset["goals_by_category"][Path(ep["scene_id"]).name+"_"+ep["object_category"]]
    views=[[str(g["object_id"]),[v["agent_state"]["position"] for v in g["view_points"]]] for g in goals]
    if canonical(ep)!=ident["episode_sha256"] or canonical(views)!=sel["goal_views_sha"] or sel["start_position"]!=ep["start_position"] or sel["start_rotation"]!=ep["start_rotation"]:
        raise ValueError("Cannot bind the native origin/goal instances")
    goals={str(g["object_id"]):g for g in goals if g.get("view_points")}
    scene,=[x for x in read(manifest)["inventory"] if x["scene"]==ident["scene"]]
    semantic,labels=(Path(scene["assets"][name]["path"]) for name in ("semantic_mesh","semantic_labels"))
    assets={}
    for name,file in (("semantic_mesh",semantic),("semantic_labels",labels)):
        if sha(file)!=scene["assets"][name]["sha256"]:
            raise ValueError(name+" changed")
        assets[name]=dict(path=str(file),sha256=sha(file))
    with labels.open() as stream:
        next(stream)
        table={r[0]:r[1:] for r in csv.reader(stream)}
    colors={key:np.frombuffer(bytes.fromhex(table[key][0]),dtype=np.uint8).astype(int) for key in goals}
    boxes=mesh_boxes(semantic,colors,0)
    expanded=mesh_boxes(semantic,colors,1)
    for key,box in boxes.items():
        center=(np.array(box["min"])+box["max"])/2
        error=float(np.linalg.norm(center-goals[key]["position"]))
        if error>.05:
            raise ValueError("Mesh axes/official object coordinates fail the 5 cm check")
        box.update(official_center_m=goals[key]["position"],center_error_m=error,semantic_label=table[key],
                   official_view_count=len(goals[key]["view_points"]))
    config=yaml.safe_load((d/"hydra/.hydra/config.yaml").read_text())["habitat"]
    sens=config["simulator"]["agents"]["main_agent"]["sim_sensors"]
    rgb,depth=sens["rgb_sensor"],sens["depth_sensor"]
    for s in (rgb,depth):
        if [s["width"],s["height"],s["hfov"],s["position"],s["orientation"]]!=[640,480,79,[0.,.88,0.],[0.,0.,0.]]:
            raise ValueError("Unregistered camera intrinsics or mount")
    if depth["min_depth"]!=.5 or depth["max_depth"]!=5:
        raise ValueError("Changed sensor range")
    angles=config["task"]["actions"]
    f=320/np.tan(np.deg2rad(rgb["hfov"]/2))
    sequence=[json.loads(line) for line in (d/"prefix.jsonl").read_text().splitlines()]
    events=[json.loads(line) for line in (d/"ch4_surface_memory.jsonl").read_text().splitlines()]
    source,=[e for e in events if e["t"]==17 and e["event"]=="surface"]
    origin=np.array(ep["start_position"])
    base=Rotation.from_quat(ep["start_rotation"]).as_matrix()
    # The native map's x,y,z mean start-forward, start-left, up. Habitat camera
    # coordinates use right, up, backwards. The actual logged GPS checks the conversion.
    def to_world(xyz):
        x,y,z=xyz
        return origin+base@np.array([-y,z,-x])
    point=np.array(source["cue"]["xyz"])
    source_world=to_world(point)
    current=origin.copy();yaw=pitch=0.;frames={}
    for t in range(21):
        step=sequence[t];act=step["action"]
        rot=base@Rotation.from_euler("y",yaw,degrees=True).as_matrix()
        if t in (17,20):
            if abs(pitch)>1.e-6:
                raise ValueError("Unexpected non-level camera")
            cam=current+[0,.88,0]
            dec,=[e for e in events if e["event"]=="decision" and e["t"]==t]
            gps=np.array(step["gps"]); native_pos=np.array([-gps[2],-gps[0],gps[1]])
            native_world=to_world(native_pos)
            yaw_err=abs((yaw-dec["yaw"]+180)%360-180)
            err=float(np.linalg.norm(current-native_world))
            if yaw_err>1e-3 or err>.001 or not np.allclose(native_pos[:2],dec["xy"],rtol=0,atol=.001):
                raise ValueError("Turn/forward reconstruction disagrees with actual pose sensors")
            projection={}
            for key in goals:
                bb=source["box"] if t==17 else None
                projection[key]=dict(raw=project_bounds(boxes[key],cam,rot,f,0,bb),
                                     padded=project_bounds(expanded[key],cam,rot,f,.05,bb))
            frame=dict(body_world_m=current.tolist(),camera_world_m=cam.tolist(),world_forward=(-rot[:,2]).tolist(),
                       relative_yaw_deg=float((yaw+180)%360-180),relative_pitch_deg=pitch,recorded_yaw_deg=dec["yaw"],
                       recorded_gps_m=gps.tolist(),gps_reconstruction_error_m=err,yaw_error_deg=yaw_err,
                       native_rgb_tensor_sha=step["pre"]["rgb"],native_depth_tensor_sha=step["pre"]["depth"],instances=projection)
            if t==17:
                delta=(source_world-cam)@rot;z=-delta[2]
                pixel=np.array([320+f*delta[0]/z,240-f*delta[1]/z])
                az=np.deg2rad(source["cue"]["yaw"]);v=point-np.array(source["cue"]["eye"])
                native_z=v[0]*np.cos(az)+v[1]*np.sin(az)
                native_left=-v[0]*np.sin(az)+v[1]*np.cos(az)
                native_px=np.array([320-f*native_left/native_z,240-f*v[2]/native_z])
                bx,by,ex,ey=source["box"]
                if (np.linalg.norm(native_px-pixel)>.001 or np.max(np.abs(native_px-np.rint(native_px)))>.001
                        or not (bx<=pixel[0]<=ex and by<=pixel[1]<=ey)):
                    raise ValueError("Measured ray fails its original native sensor pixel/bbox check")
                frame["observed_surface"]=dict(recorded=source,world_xyz_m=source_world.tolist(),ray_distance_m=float(np.linalg.norm(delta)),
                       optical_depth_m=float(z),projection_world_px=pixel.tolist(),projection_native_axes_px=native_px.tolist(),
                       native_pixel_center_residual_px=float(np.max(np.abs(native_px-np.rint(native_px)))))
            frames[str(t)]=frame
        if t==20:
            break
        if act==1:
            length=float(np.linalg.norm(np.subtract(sequence[t+1]["gps"],step["gps"])))
            if abs(length-.25)>.001:
                raise ValueError("Unexpected translation during replay")
            current=current-.25*rot[:,2]
        elif act in (2,3):
            yaw+=30. if act==2 else -30.
        elif act in (4,5):
            pitch+=angles["look_up"]["tilt_angle"] if act==4 else -angles["look_down"]["tilt_angle"]
        else:
            raise ValueError("Unsupported prelandmark command")
    input_files=[pair_path,rec_path,manifest,d/"selected_live.json",d/"identity.json",d/"prefix.jsonl",
                 d/"ch4_surface_memory.jsonl",d/"hydra/.hydra/config.yaml",d/"merge_images/1/17.jpg",d/"merge_images/1/20.jpg"]
    result=dict(uid=pair["uid"],units="metres, degrees, image pixels; t is zero-based pre-action index",
        basis="Semantic glTF P=(x,y,z) becomes Habitat (x,z,-y). All nodes of this asset are identity transforms. World-from-camera uses actual selected start xyzw, cumulative body turns and the recorded level mount. Image origin upper left, +u right, +v down. Physical box bounds include backfaces and ignore occlusion.",
        mesh_selection="IEC sRGB encoding of normalized linear UNSIGNED_SHORT COLOR_0, nearest 8-bit channel. Include all triangles incident on any target-colour vertex, not just those with three matching vertices. Padded analysis allows +/-1 in each 8-bit channel, then +/-5cm per world coordinate and +/-1 native image pixel in overlap tests.",
        checks=dict(official_center_tolerance_m=.05,gps_tolerance_m=.001,yaw_tolerance_deg=.001,reprojection_tolerance_px=.001),
        viewport=dict(width_px=640,height_px=480,cx=320,cy=240,fx=float(f),fy=float(f),hfov_deg=79,
                      range_m=[.5,5.],max_possible_measured_corner_ray_m=float(5*np.sqrt(1+(320/f)**2+(240/f)**2))),
        source_dataset_sha=ident["shard_sha256"],assets=assets,objects=boxes,expanded_color_boxes=expanded,
        frames=frames,input_sha256={str(p):sha(p) for p in input_files},code_sha=sha(Path(__file__)),
        conclusion="At t17 neither official mesh's projected box intersects the weak detector box; neither can supply the recorded metric point. At t20 object 75 lies behind the camera; 781 can project into the image but is outside measured depth range. RGB occlusion/pixel counts require the separately bound semantic camera. No simulator or detector was called.")
    if not all(v["padded"]["disjoint_from_t17_detection"] is True for v in frames["17"]["instances"].values()):
        raise ValueError("Exclusion did not survive the uncertainty margin")
    out.mkdir(parents=True,exist_ok=False)
    (out/"sofa_source_geometry.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print({k:v["padded"] for k,v in frames["17"]["instances"].items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("study","manifest","out"):
        parser.add_argument(field,type=Path)
    a=parser.parse_args();run(a.study,a.manifest,a.out)
