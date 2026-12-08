"""Evaluate the retained alternative-route toilet proposal using deployed SAM, VQA and cloud code."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("observation",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--qwen-port",type=int)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    wave=a.root/"experiments/aa_wave1_20261203_01"
    hist=json.loads((wave/"arms/ep83_A0/historical_runtime.json").read_text())["paths"]
    deploy=Path("/home/zyq/BeliefMapNav-repro/c9800d0-gpu0-vqa-v2-fa7d56b")
    sys.path[:]=[str(deploy),str(a.root/"scripts"),str(a.root/"named_review_20261207/semantic"),*[s for s in hist if s]]
    import cv2
    import numpy as np
    import requests
    import re
    from candidate_forks import method
    from vlfm.vlm.server_wrapper import image_to_str,str_to_bool_arr
    from probe_action_geometry import checksum
    policy=deploy/"vlfm/policy/base_objectnav_policy.py"
    if a.qwen_port is not None:
        from openai import OpenAI
        import httpx
        from vlfm.vlm.openai_api import OpenAI_API
        q=OpenAI_API.__new__(OpenAI_API)
        q.gpt_client=OpenAI(api_key="local",base_url=f"http://127.0.0.1:{a.qwen_port}/v1",max_retries=0,
                            timeout=160,http_client=httpx.Client(trust_env=False,timeout=160))
        q.model="Qwen/Qwen3.5-9B"
        q.request_kwargs={"extra_body":{"chat_template_kwargs":{"enable_thinking":False}}}
        rec=json.loads((a.out/"candidate.json").read_text())
        im=cv2.cvtColor(cv2.imread(str(a.out/"annotated.png")),cv2.COLOR_BGR2RGB)
        assert hashlib.sha256(im.tobytes()).hexdigest()==rec["annotated_sha"]
        answer=q.detection_refinement(im,"toilet")
        parse=method(policy,None,"parse_vqa_binary_answer",dict(re=re))
        try:
            result=parse(answer)
        except ValueError:
            result="no"
        with (a.out/"verification.json").open("x") as f:
            json.dump(dict(answer=answer,decision=result,server=a.qwen_port,model=q.model,input_sha=rec["annotated_sha"],
                           model_listing=[m.id for m in q.gpt_client.models.list().data],
                           prompt_code_sha=checksum(deploy/"vlfm/vlm/openai_api.py")),f,indent=2)
        return
    from vlfm.mapping.object_point_cloud_map import ObjectPointCloudMap
    from vlfm.utils.geometry_utils import get_fov
    from depth_camera_filtering import filter_depth
    from probe_aa_selected_point import read_functions,inverse_matches
    from probe_aa_source_instances import policy_pose
    from habitat.tasks.nav.nav import HeadingSensor
    from habitat_sim.utils.common import quat_from_coeffs
    from replay_full_opportunities import run_config
    obs=np.load(a.observation)
    rgb,labels,raw=obs["rgb"],obs["labels"],obs["depth"]
    gt=labels==202
    assert gt.sum()==1677
    uid="p53SfW6mjZe:91"
    with (a.root/"data/episode_master_index.csv").open() as f:
        row=next(r for r in csv.DictReader(f) if r["episode_uid"]==uid)
    _,flat,_=run_config(Path(row["provenance_path"]).with_name("stderr.log"))
    cam={k.rsplit(".",1)[-1]:v for k,v in flat.items() if k.startswith("habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.")}
    h,w=labels.shape
    session=requests.Session()
    session.trust_env=False
    img=image_to_str(rgb,quality=90)
    def post(endpoint,data):
        r=session.post("http://127.0.0.1:"+endpoint,json=data,timeout=(3,45),allow_redirects=False)
        r.raise_for_status()
        return r.json()
    det=post("16684/yolov7",dict(image=img))
    proposals=[(np.asarray(bb)*[w,h,w,h],pr) for bb,tag,pr in zip(det["boxes"],det["phrases"],det["logits"]) if tag=="toilet" and pr>=.80]
    (box,score),=proposals
    assert abs(score-.8427734375)<1e-6
    raw_mask=post("16683/mobile_sam",dict(image=img,bbox=box.tolist()))
    binary=str_to_bool_arr(raw_mask["cropped_mask"],labels.shape)
    mask=binary.astype(bool)
    hits=int((gt&mask).sum())
    kont,_=cv2.findContours(binary,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    annotated=cv2.drawContours(rgb.copy(),kont,-1,(255,0,0),2)
    offset=method(policy,"BaseObjectNavPolicy","too_offset",dict(cv2=cv2,np=np))
    vector_tf,_,_=read_functions(deploy/"vlfm")
    ep=dict(start_position=obs["start_position"],start_rotation=obs["start_rotation"])
    robot_xy=policy_pose(ep,obs["body"])[:2]
    camera_xyz=np.array([*robot_xy,cam["position"][1]])
    q0=quat_from_coeffs(obs["start_rotation"]); qbody=quat_from_coeffs(obs["body_rotation_xyzw"])
    yaw=float(HeadingSensor._quat_to_xy_heading(None,qbody.inverse()*q0)[0])
    pitch=float(-obs["pitch"])
    matrix=vector_tf(camera_xyz,yaw,np.radians(pitch),0.)
    lo,hi=cam["min_depth"],cam["max_depth"]
    depth=filter_depth((raw.clip(lo,hi)-lo)/(hi-lo),blur_type=None)
    focal=w/(2*np.tan(np.radians(cam["hfov"])/2))
    erode=flat["habitat_baselines.rl.policy.object_map_erosion_size"]
    valid=cv2.erode(binary*255,None,iterations=erode)>0
    def median_true(a):
        return float(np.median(a)) if len(a) else None
    vals,counts=np.unique(labels[mask],return_counts=True)
    record=dict(uid=uid,t=433,observation_sha=checksum(a.observation),logit=score,box=box.tolist(),
                box_source="archived-model YOLO service",mask_pixels=int(mask.sum()),legal_pixels=int(gt.sum()),
                intersection_pixels=hits,mask_precision=hits/max(1,int(mask.sum())),mask_recall=hits/int(gt.sum()),
                mask_iou=hits/max(1,int((mask|gt).sum())),sam_label_counts={int(v):int(n) for v,n in zip(vals,counts)},
                image_depth_median_mask_m=median_true(raw[mask]),image_depth_median_matching_m=median_true(raw[mask&gt]),
                too_offset=bool(offset(None,binary)),annotated_sha=hashlib.sha256(annotated.tobytes()).hexdigest(),
                yaw=yaw,pitch=pitch,robot_xy=robot_xy.tolist(),parameters=dict(focal=focal,erosion=erode,min_depth=lo,max_depth=hi),
                fork_assumption="This is the first accepted instance; prior object store empty. Trials condition on acceptance by VQA.",trials=[])
    for seed in range(5):
        mapper=ObjectPointCloudMap(erode)
        mapper.reset()
        np.random.seed(seed)
        mapper.update_map("toilet",depth,binary,matrix,lo,hi,focal,focal)
        count=len(mapper.clouds.get("toilet",[]))
        mapper.update_explored(matrix,hi,get_fov(focal,w))
        trial=dict(seed=seed,points_before_update_explored=count,points_after=len(mapper.clouds.get("toilet",[])))
        if mapper.has_object("toilet"):
            xy=mapper.get_best_object("toilet",robot_xy)
            cloud=mapper.get_target_cloud("toilet")
            matching=cloud[np.max(np.abs(cloud[:,:2]-xy),axis=1)<1e-6]
            uv=[]
            for xyz in np.unique(matching[:,:3],axis=0):
                for match in inverse_matches(xyz,[(pitch,matrix)],focal,valid):
                    u,v=match["u"],match["v"]
                    uv.append(dict(u=u,v=v,semantic_id=int(labels[v,u]),depth_m=float(raw[v,u])))
            trial.update(aim_xy=xy.tolist(),matching_pixels=uv)
        record["trials"].append(trial)
    assert cv2.imwrite(str(a.out/"annotated.png"),cv2.cvtColor(annotated,cv2.COLOR_RGB2BGR))
    with (a.out/"candidate.json").open("x") as f:
        json.dump(record,f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
