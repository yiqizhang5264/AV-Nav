"""Audit two previously matched handoffs with software-rendered RGB, semantic labels and archived mask contours."""
import argparse
import ctypes
import json
import os
from pathlib import Path

import cv2
import numpy as np

import probe_action_geometry as geometry
import probe_habitat_motion as motion
import probe_semantic_windows as sem
from build_episode_index import checksum
from probe_aa_source_instances import checked_mask


def red_markup(path, raw_rgb):
    composite = cv2.imread(str(path))
    h,w = raw_rgb.shape[:2]
    height = composite.shape[0]
    width = int(w*height/h)
    panel = cv2.cvtColor(composite[:,:width],cv2.COLOR_BGR2RGB)
    archived = cv2.resize(panel,(w,h),interpolation=cv2.INTER_AREA).astype(np.int16)
    raw = raw_rgb.astype(np.int16)
    def is_red(image, level, margin):
        return ((image[:,:,0] >= level) & (image[:,:,0]-image[:,:,1] >= margin)
                & (image[:,:,0]-image[:,:,2] >= margin))
    added = is_red(archived,170,90) & ~is_red(raw,125,40)
    # Apply the same title exclusion as the historical RGB comparison, in sensor coordinates.
    title_rows = int(np.ceil(max(56,np.ceil(.06*height))*h/height))
    added[:title_rows] = False
    return added, title_rows


def dilate2(binary):
    return cv2.dilate(binary.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))).astype(bool)


def fraction(a,b):
    n = int(a.sum())
    return None if not n else int((a & b).sum())/n


def observed_annotations(markup,labels,ids):
    counts = {i:int((labels==i).sum()) for i in ids}
    return dict(red_pixels=int(markup.sum()), near_instance=dict(
        (i,fraction(markup,dilate2(labels==i))) for i in ids), visible_px=counts)


def compare_mask(markup, mask, title_rows):
    contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    stroke=cv2.drawContours(np.zeros(mask.shape,np.uint8),contours,-1,1,2).astype(bool)
    stroke[:title_rows]=False
    return dict(precision_within_2px=fraction(markup,dilate2(stroke)),
                recall_within_2px=fraction(stroke,dilate2(markup)))


def gl_renderer():
    gl=ctypes.CDLL("libGL.so.1")
    gl.glGetString.argtypes=[ctypes.c_uint]
    gl.glGetString.restype=ctypes.c_char_p
    renderer=gl.glGetString(0x1F01)
    if renderer is None or not renderer.startswith(b"llvmpipe"):
        raise RuntimeError(f"Expected a Mesa llvmpipe CPU renderer, received {renderer}")
    return renderer.decode()


def audit(hs,row,record,steps,calibration):
    uid=row["episode_uid"]
    log=Path(row["provenance_path"]).with_name("stderr.log")
    run=geometry.settings(log)
    flat,_=geometry.extract_config(log)
    ep,mesh,key,groups,dataset_sha=geometry.episode_geometry(row,run)
    if (record["status"]!="aligned" or dataset_sha!=record["dataset_sha256"] or
            row["dataset_row_sha256"]!=record["episode_row_sha256"]):
        raise ValueError("Archived dataset reference mismatch")
    goals=geometry.load_dataset(Path(row["dataset_file"]))[0]["goals_by_category"][key]
    actions=geometry.read_actions(row)
    import hashlib
    if hashlib.sha256(bytes(actions)).hexdigest()!=record["actions_sha256"]:
        raise ValueError("Action digest mismatch")
    specs,camera,tilt=sem.camera_and_actions(hs,flat)
    cfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
    sc=cfg.sim_cfg
    sc.create_renderer=sc.requires_textures=sc.load_semantic_mesh=True
    sc.gpu_device_id=-1
    cfg.agents[0].sensor_specifications=specs
    engine=hs.Simulator(hs.Configuration(sc,cfg.agents))
    try:
        renderer=gl_renderer()
        table_path=mesh.with_name(mesh.name.replace(".basis.navmesh",".semantic.txt"))
        table=sem.semantic_table(table_path)
        mapping=sem.goal_mapping(engine.semantic_scene,table,goals,row["target_category"])
        if not mapping["aligned"]:
            raise ValueError("Dataset, palette and simulator disagree about the target IDs")
        labels={}
        rgbs,hist,frames,poses,distance=sem.observe(hs,engine,ep,actions,steps,np.concatenate([g[2] for g in groups]),
                                                    tilt,retain_labels=labels)
        endpoint=[distance(poses[j]) for j in [-2,-1]]
        nominal=[record["replay_pre_m"],record["replay_post_m"]]
        errors=[abs(a-b) for a,b in zip(endpoint,nominal)]
        step_errors=[abs(frames[t]["pre_distance_m"]-record["cached_distance_trace_m"][t]) for t in steps]
        if max(errors+step_errors)>1e-5:
            raise ValueError("Rendered trajectory left archived navmesh path")
    finally:
        engine.close()
    files={t:Path(row["image_dir"])/(str(t)+".jpg") for t in steps}
    refs={t:sem.archived_panel(cv2,p,camera) for t,p in files.items()}
    photo=sem.compare_window(cv2,steps,refs,rgbs)
    sample=[]
    ids=sorted(int(g["object_id"]) for g in goals)
    for t in steps:
        fr=frames[t]; registered=photo[t]["aligned"]
        markup,title_rows=red_markup(files[t],rgbs[t])
        per_id=observed_annotations(markup,labels[t],ids) if registered else None
        item=dict(t=t,action=actions[t],pre_geodesic_m=fr["pre_distance_m"],post_geodesic_m=fr["post_distance_m"],
                  stop_legal=fr["pre_distance_m"]<record["radius_m"],rgb_registration=photo[t],
                  semantic=sem.historical_pixels(hist[t],table,mapping,True,registered),
                  annotation_overlap=per_id)
        if calibration is not None:
            reference,sources,mask_dir=calibration
            expected=next(r for r in reference["results"] if r["step"]==t)
            source=next(s for s in sources if s["source_id"]==expected["source_id"])
            if source["step"]!=t or source["mask"]["binary_sha256"]!=expected["mask_sha256"] or expected["reasons"]:
                raise ValueError("Calibration mask reference differs")
            original=checked_mask(mask_dir,source)
            gold={r["id"]:r["visible_instance_pixels"] for r in expected["overlap"]["by_instance"]}
            item["calibration"]=dict(original_visible_px=gold,actual_minus_original_px={i:hist[t].get(i,0)-gold[i] for i in ids},
                                     mask_sha256=expected["mask_sha256"],**compare_mask(markup,original,title_rows))
        sample.append(item)
    return dict(uid=uid,runtime_renderer=renderer,policy_sha256=row["policy_sha256"],dataset_sha256=dataset_sha,
                actions_sha256=record["actions_sha256"],semantic_palette_sha256=checksum(table_path),
                episode_sha256=row["dataset_row_sha256"],config_sha256=record["config_sha256"],
                registered=sum(x["semantic"] is not None for x in sample),sample=sample,
                rgb_gate=sem.GATES,max_geometry_error_m=max(errors+step_errors),legal_windows=record["opportunities"]["intervals"],
                legal_objects=mapping["goals"],image_dir=row["image_dir"],scene=str(mesh),outcome=record["opportunities"]["stopped_inside"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="" or os.environ.get("LIBGL_ALWAYS_SOFTWARE")!="1":
        raise RuntimeError("Use the isolated Mesa software environment")
    import habitat_sim as hs
    if hs.__version__.split("+")[0]!="0.2.5":
        raise ValueError("Required Habitat-Sim 0.2.5")
    root=a.root.resolve()
    master_file=root/"data/episode_master_index.csv"; ref_file=root/"diagnostics/full_opportunities_01/episodes.jsonl"
    handoffs=root/"diagnostics/negative_control_screen_01.json"
    cohort=json.loads(handoffs.read_text())
    top=cohort["pairs"][0]
    if not all(top[k] for k in ("scene_match","config_match","attempt_match")):
        raise ValueError("Screening cohort has changed")
    observed={r["uid"]:r for r in cohort["candidates"]}
    wave=root/"experiments/aa_wave1_20261203_01"
    cpath=wave/"semantic83.json"; spath=wave/"sources83/sources.json"
    calibration=(json.loads(cpath.read_text()),json.loads(spath.read_text()),wave/"paired_02/ep83_L/observer.jsonl.masks")
    cases=[(calibration[0]["uid"],calibration[0]["selected_steps"],calibration)]
    for k in ("failure","success"):
        u=top[k]; t=observed[u]["step"]
        cases.append((u,list(range(t-3,t+5)),None))
    master={r["episode_uid"]:r for r in geometry.read_csv(master_file)}
    with ref_file.open() as f:
        native={r["episode_uid"]:r for r in map(json.loads,f) if r["episode_uid"] in {u for u,_,_ in cases}}
    results=[audit(hs,master[u],native[u],ts,c) for u,ts,c in cases]
    for r in results[1:]:
        s=observed[r["uid"]]
        r.update(invalidation=s["step"],invalidation_action_lf=s["step_lf"],invalidation_print_lfs=s["prints"],
                 proxy_in_window=[dict(t=t,action_lf=lf) for t,lf in zip(s["post_proxy_steps"],s["post_proxy_step_lf"])
                                  if t in {x["t"] for x in r["sample"]}])
    out=dict(cases=results,inputs={str(q.relative_to(root)):checksum(q) for q in (cpath,spath,master_file,ref_file,handoffs)},
             code_sha256=checksum(Path(__file__)),selector_sha256=checksum(root/"scripts/mesa_software_device.c"),
             meaning="Photo alignment uses the existing independently thresholded archived-JPEG registration gates. "
             "Red pixels are image markup not present in the corresponding software RGB, including possible box strokes. "
             "near_instance gives their fraction within a 2-pixel dilation of each instance in native sensor coordinates. "
             "Neither this fraction nor visibility identifies any exact point chosen by get_best_object.")
    with a.out.open("x",encoding="utf-8") as f:
        json.dump(out,f,ensure_ascii=False,indent=2,allow_nan=False);f.write("\n")
    print([(x["uid"],x["registered"]) for x in results])


if __name__=="__main__":
    main()

