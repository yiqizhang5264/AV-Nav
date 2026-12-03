"""Run the deployed target detector on four verified successor RGBs in one short process."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):
            h.update(b)
    return h.hexdigest()


def module(name, path, digest):
    if sha(path)!=digest:
        raise ValueError(f"Source mismatch: {path}")
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def render(root, arm, report, selected):
    import habitat_sim as hs
    import numpy as np
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from run_aa_sentinel import indexed
    from audit_aa_candidate_sources import jsonl

    t=report["t"]
    trace=arm/"observer.jsonl"
    if sha(trace)!=report["sha256"]["observer"]:
        raise ValueError("Wrong observer trace")
    rows=list(jsonl(trace))[1:]
    row=dict(indexed(root,selected["uid"]),source_root=str(arm/"workspace"))
    flat,block=geo.extract_config(arm/"stderr.log")
    settings=geo.settings(arm/"stderr.log")
    ep,mesh,key,g,digest=geo.episode_geometry(row,settings)
    if (digest!=report["sha256"]["dataset"] or block["extracted_block_sha256"]!=report["sha256"]["config"]
            or ep["object_category"]!=selected["category"] or selected["uid"]!=report["uid"]):
        raise ValueError("Episode, target or configuration changed")
    views=np.concatenate([v for _,_,v in g])
    specs,_,tilt=sem.camera_and_actions(hs,flat)
    cfg,_=motion.create_config(hs,row,ep,mesh,settings,flat)
    cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
    cfg.sim_cfg.gpu_device_id=0
    cfg.agents[0].sensor_specifications=specs
    out=[]
    prefix=[r["action"] for r in rows[:t]]
    if hashlib.sha256(bytes(prefix)).hexdigest()!=report["source_action_prefix_sha256"]:
        raise ValueError("Different action prefix")
    for branch in ("factual","admitted"):
        b=report["branches"][branch]
        engine=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
        try:
            rgb,_,_,_,_=sem.observe(hs,engine,ep,prefix+[b["action"],0],[t+1],views,tilt)
        finally:
            engine.close()
        image=rgb[t+1]
        image_sha=hashlib.sha256(image.tobytes()).hexdigest()
        if image_sha!=b["frames"][1]["rgb_sha256"]:
            raise ValueError("Successor RGB changed")
        def ref(r):
            view,=[v for v in r["views"] if v["camera"]==0]
            return dict(t=r["t"],stages=r["detectors"],accepted=view["accepted_boxes"])
        same=[ref(r) for r in rows if any(v.get("rgb_sha256")==image_sha for v in r["views"])]
        out.append((image,dict(uid=selected["uid"],branch=branch,t=t+1,action=b["action"],rgb_sha256=image_sha,
                             target=selected["category"],same_archived_rgbs=same,
                             factual_reference=ref(rows[t+1]) if branch=="factual" else None,
                             coco_threshold=flat["habitat_baselines.rl.policy.coco_threshold"],
                             non_coco_threshold=flat["habitat_baselines.rl.policy.non_coco_threshold"])))
    return out


def score(det, target, stage, model, threshold):
    hits=[i for i,k in enumerate(det.phrases) if k==target]
    matches=[[det.phrases[i],float(det.logits[i]),det.boxes[i].tolist()] for i in hits[:8]]
    raw=dict(stage=stage, model=model, count=len(det.phrases),matching=len(hits),matches=matches)
    det.filter_by_class([target])
    det.filter_by_conf(threshold)
    return raw,det.to_json()


def compare(r,reference):
    if reference is None:
        return None
    stages=[s["raw"] for s in r["stages"]]
    return dict(raw_stages_exact=stages==reference["stages"],
                primary_stage_exact=stages[0]==reference["stages"][0],
                accepted_count_exact=None if r["accepted"] is None else r["accepted"]==reference["accepted"])


def detect(items, wave, target_runtime, tmp):
    import requests
    import torch
    meta=read(wave/"services/yolov7.json")
    archive_weight=Path(meta["weight"])
    service=archive_weight.parents[1]
    work=Path(meta["cwd"])
    weight=archive_weight.resolve()
    service_mod=service/"vlfm/vlm/yolov7.py"
    if (sha(service_mod)!=meta["module_sha256"] or meta["module_sha256"]!="ee4dacce1f16080afd33688d00fc40bd60c7fb948f2a7ce8f5be7a04743a8080"
            or sha(weight)!="b370120a414bf32b5d65fc808e5a32c8d9b3c63902d1bc41894fc9d86eccf9cb"
            or not torch.cuda.is_available()):
        raise ValueError("Original YOLO service source, weights or CUDA unavailable")
    # The original TracedModel saves a .pt in its cwd during initialization.
    # Use a temporary working directory to retain read-only historical assets.
    (tmp/"yolov7").symlink_to((work/"yolov7").resolve(),target_is_directory=True)
    os.chdir(tmp)
    sys.path.insert(0,str(service))
    if "vlfm" in sys.modules:
        raise RuntimeError("Detector server must import its own package before any policy-side vlfm")
    from vlfm.vlm import yolov7 as server
    if Path(server.__file__).resolve()!=service_mod.resolve():
        raise ValueError("Wrong YOLO module origin")
    policy_codec=module("bmn_client_codec",target_runtime/"vlfm/vlm/server_wrapper.py",
                        "cbc78100fa58fa0bafeb281d7423d4f53d8da7be406e9d9249fe51d0cf2ed528")
    client=module("bmn_client_detections",target_runtime/"vlfm/vlm/detections.py",
                  "a1e8658aed1315b77afc0a5f5e9a940ee3ee8ae6ffd7468c6af1545da45b281a")
    classes=module("bmn_client_coco",target_runtime/"vlfm/vlm/coco_classes.py",
                   "d21e10cdd1b93650e0c6d6becae42aaaa149b9f042376bc689b5ba0a1d83b557").COCO_CLASSES
    port=int(read(wave/"wave1_summary.json")["services"]["worker_ports"]["GROUNDING_DINO_PORT"])
    session=requests.Session()
    session.trust_env=False
    model=server.YOLOv7(str(weight))
    if not model.half_precision:
        raise ValueError("Expected the deployed FP16 path")
    results=[]
    for image,r in items:
        target=r["target"]
        if target not in classes:
            raise ValueError("Only the audited COCO-first policy route is supported")
        encoded=policy_codec.image_to_str(image,quality=90)
        decoded=server.str_to_image(encoded)
        det=client.ObjectDetections.from_json(model.predict(decoded).to_json(),image_source=image)
        raw,kept=score(det,target,"primary_raw","YOLO",r["coco_threshold"])
        r.update(stages=[dict(raw=raw,kept=kept)],transport_decoded_sha256=hashlib.sha256(decoded.tobytes()).hexdigest())
        r["accepted"]=len(kept["phrases"])
        if r["accepted"]==0:
            # Reuse only the locally hosted baseline service. No redirects,
            # proxies, service startup or outward network fallback.
            try:
                response=session.post(f"http://127.0.0.1:{port}/gdino",json=dict(image=encoded,caption=target),
                                      timeout=(2,25),allow_redirects=False)
                if response.status_code!=200:
                    raise OSError(f"HTTP {response.status_code}")
                obj=client.ObjectDetections.from_json(response.json(),image_source=image)
                raw,kept=score(obj,target,"fallback_raw","DINO",r["non_coco_threshold"])
                r["stages"].append(dict(raw=raw,kept=kept))
                r["accepted"]=len(kept["phrases"])
            except (OSError,requests.RequestException,ValueError,KeyError) as exc:
                r["fallback_unavailable"]=type(exc).__name__
                r["accepted"]=None
        r["factual_comparison"]=compare(r,r["factual_reference"])
        r["repeated_image_comparisons"]=[dict(t=ref["t"],**compare(r,ref)) for ref in r["same_archived_rgbs"]]
        results.append(r)
    session.close()
    return results,dict(yolo_server_file=str(service_mod),yolo_module_sha256=meta["module_sha256"],
                        yolo_weights_sha256=sha(weight),yolo_service_commit=meta["service_source_commit"],
                        yolo_wrapper_sha256=sha(service/"vlfm/vlm/server_wrapper.py"),
                        yolo_utils_resolved=str((work/"yolov7").resolve()),torch=str(torch.__version__),
                        device=torch.cuda.get_device_name(),dino_loopback_port=port,
                        preprocessing="worker JPEG quality 90 -> service decode -> original YOLOv7 FP16 model -> JSON -> worker filters")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("wave",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--pair",nargs=2,action="append",required=True,metavar=("ARM","NEXT_VIEW_JSON"))
    a=p.parse_args()
    wave=a.wave.resolve()
    out=a.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    paths=[(Path(arm).resolve(),Path(v).resolve()) for arm,v in a.pair]
    first=paths[0][0]
    his=read(first/"historical_runtime.json")["paths"]
    sys.path[:]=[str(Path(__file__).resolve().parent),str(first/"workspace"),*[s for s in his if s]]
    items=[]
    hashes={}
    for arm,v in paths:
        if arm.parents[1]!=wave or read(arm/"historical_runtime.json")["paths"]!=his:
            raise ValueError("Inputs belong to different wave or package lineage")
        cases=render(a.root.resolve(),arm,read(v),read(arm/"selected.json"))
        items.extend(cases)
        hashes[cases[0][1]["uid"]]=sha(v)
    old_cwd=Path.cwd()
    with tempfile.TemporaryDirectory(prefix="bmn_detect_",dir=out.parent) as scratch:
        try:
            results,provenance=detect(items,wave,wave/"runtime",Path(scratch))
        finally:
            os.chdir(old_cwd)
    controls=[r["factual_comparison"] for r in results if r["branch"]=="factual"]
    report=dict(results=results,source_view_reports_sha256=hashes,script_sha256=sha(Path(__file__)),
                all_factual_controls_exact=all(c["raw_stages_exact"] and c["accepted_count_exact"] for c in controls),
                provenance=provenance,scope="Target detection only. The separate stair request does not affect returned target boxes. "
                "No segmentation, VQA, candidate confirmation, new policy decision or episode outcome was measured.")
    with out.open("x",encoding="utf-8") as f:
        json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")
    for r in results:
        print(r["uid"],r["branch"],r["accepted"],r["factual_comparison"])


if __name__=="__main__":
    main()
