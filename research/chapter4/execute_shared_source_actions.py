"""Render each unique preregistered physical path after the shared prediction seal."""
import argparse
import fcntl
import gzip
import json
from pathlib import Path
import time

from blind_source180 import bootstrap,digest,module,read,write


def collect_actions(v,sim,row,ep,goals,det,source,choices,out):
    np=v.np;cv2=v.cv2
    uid=row["row_sha256"];public=source/uid;origin=read(public/"result.json")
    agent=sim.get_agent(0);v.set_start(agent,ep)
    for i in range(origin["scan_turns"]):agent.act(3)
    obs=sim.get_sensor_observations();rgb=v.rgb_only(obs)
    if digest(rgb.tobytes())!=origin["rgb_sha256"]:raise ValueError("source RGB failed exact restoration")
    base=agent.get_state()
    with np.load(public/"source.npz") as f:
        oldmask=f["predicted_mask"];depth_norm=f["depth_norm"]
    normalized=(np.clip(obs["depth"].squeeze(),.5,5.)-.5)/4.5
    if not np.array_equal(depth_norm,normalized):raise ValueError("native source metric normalization differs")
    case=dict(row_sha256=uid,scene=row["scene"],row_index=row["row_index"],category=row["category"],
              raw_episode_id=row["raw_episode_id"],acquired=origin["acquired"],
              prefix=[dict(right_turns=origin["scan_turns"],rgb_sha256=origin["rgb_sha256"])],branches={})
    for name,commands in choices.items():
        agent.set_state(base,True)
        if digest(v.rgb_only(sim.get_sensor_observations()).tobytes())!=origin["rgb_sha256"]:
            raise ValueError("camera reset differs across arms")
        motions=[]
        for cmd in commands:
            old=agent.get_state().position.copy();collision=bool(agent.act(cmd));length=float(np.linalg.norm(agent.get_state().position-old))
            motions.append(dict(action=cmd,collision=collision,moved_m=length))
        o=sim.get_sensor_observations();rgb=v.rgb_only(o);depth=o["depth"].squeeze()
        if commands:
            enc,boxes=det.target_boxes(rgb,row["category"])
            masks=[det.mask(enc,box,depth.shape) for box in boxes]
        else:
            boxes=origin["target_boxes"]
            enc=v.wire.image_to_str(rgb,quality=90)
            masks=[oldmask]+[det.mask(enc,box,depth.shape) for box in boxes[1:]] if boxes else []
        sem=o["sem"].squeeze()
        mask=masks[0] if masks else np.zeros(depth.shape,dtype=bool)
        eroded=cv2.erode(mask.astype("uint8"),None,iterations=5).astype(bool)
        support=eroded & (depth>.5) & (depth<=4.75) & np.isfinite(depth)
        detections=[dict(**b,gt=v.offline_metrics(sem,m,goals)) for b,m in zip(boxes,masks)]
        v.snapshot(out,name,rgb,depth,mask)
        case["branches"][name]=dict(commands=commands,motions=motions,
            achieved=all(m["action"]!=1 or abs(m["moved_m"]-.25)<.02 for m in motions),
            rgb_sha256=digest(rgb.tobytes()),depth_sha256=digest(depth.tobytes()),body_world=agent.get_state().position.tolist(),
            detections=detections,legal_pixels={str(k):int((sem==k).sum()) for k in goals},
            near_surface=dict(eroded_pixels=int(eroded.sum()),measurable_pixels=int(support.sum()),
                              legal_measurable_pixels={str(k):int((support&(sem==k)).sum()) for k in goals}))
    write(out/"result.json",case)


def run(a,v,leases):
    reg=read(a.base/"registration/manifest.json"); ready=read(a.base/"source/ready.json")
    seal=read(a.locked/"locked.json")
    if digest((a.locked/"choices.jsonl").read_bytes())!=seal["choices_sha"] or seal["source_sha"]!=ready["sources_sha256"] or seal["registration_sha"]!=ready["manifest_sha256"]:
        raise ValueError("action/source binding broken")
    plan={x["row_sha256"]:x for x in map(json.loads,(a.locked/"choices.jsonl").open())}
    if set(plan)!={r["row_sha256"] for r in reg["rows"]}:raise ValueError("full source coverage lost")
    a.out.mkdir(exist_ok=True)
    own=(a.out/"manager.lock").open("a");fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
    expected=leases.service_id(a.vision);det=v.Services(a);last=None
    protocol=dict(manifest_sha=seal["registration_sha"],choices_sha=seal["choices_sha"],source_sha=seal["source_sha"],
        code_sha=digest(Path(__file__).read_bytes()),samples=reg["rows"],aliases=v.ALIASES)
    if (a.out/"protocol.json").exists():
        if read(a.out/"protocol.json")!=protocol:raise ValueError("cannot resume altered paths or code")
    else:write(a.out/"protocol.json",protocol)
    for r in reg["rows"]:
        k=r["row_sha256"];seq=plan[k]["commands"];final=a.out/(r["scene"]+"_"+str(r["row_index"]))
        if (final/"result.json").exists() or not seq:continue
        if last!=r["scene"]:
            with gzip.open(r["source"],"rt") as f:ds=json.load(f)
            last=r["scene"];asset=reg["inventory"][last];labels=v.sem.semantic_table(Path(asset["assets"]["semantic_labels"]["path"]))
        ep=ds["episodes"][r["row_index"]]
        if digest(json.dumps(ep,sort_keys=True).encode())!=k:raise ValueError("changed registered source")
        while not final.exists():
            priority=a.gpu_lock.with_suffix(".priority")
            if priority.exists() or not leases.service_lease(a.vision.parent,expected) or v.free_gpu_mib(a.gpu)<4096:
                time.sleep(5);continue
            with a.gpu_lock.open("r+") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if priority.exists() or not leases.service_lease(a.vision.parent,expected) or v.free_gpu_mib(a.gpu)<4096:continue
                attempt=a.out/"attempts"/k;attempt.mkdir(parents=True,exist_ok=True)
                slot=attempt/f"attempt_{len(list(attempt.glob('attempt_*')))+1:03d}"
                if slot.name>"attempt_003":raise RuntimeError("unresolved attempts "+k)
                slot.mkdir()
                sim=v.build_sim(asset,a.gpu)
                try:
                    goals=ds["goals_by_category"][Path(ep["scene_id"]).name+"_"+r["category"]]
                    mapping=v.sem.goal_mapping(sim.semantic_scene,labels,[g for g in goals if g.get("view_points")],r["category"])
                    if not mapping["aligned"]:raise ValueError("invalid native HM3D semantic alignment")
                    collect_actions(v,sim,r,ep,[q["semantic_id"] for q in mapping["goals"]],det,a.base/"source",seq,slot)
                except v.requests.RequestException as err:
                    write(slot/"network_error.json",dict(kind=type(err).__name__));continue
                finally:
                    sim.close()
                slot.rename(final)
            time.sleep(.15)
    raw=[]
    for r in reg["rows"]:
        path=a.out/(r["scene"]+"_"+str(r["row_index"]))/"result.json"
        if path.exists():raw.append(read(path))
        elif plan[r["row_sha256"]]["commands"]:raise ValueError("requested arms missing")
        else:raw.append(dict(row_sha256=r["row_sha256"],scene=r["scene"],row_index=r["row_index"],category=r["category"],acquired=False,branches={}))
    index=a.out/"outcomes.jsonl"
    body="".join(json.dumps(x,sort_keys=True,allow_nan=False)+"\n" for x in raw).encode()
    if index.exists() and index.read_bytes()!=body:raise ValueError("stored output mismatch")
    if not index.exists():index.write_bytes(body)
    if not (a.out/"complete.json").exists():write(a.out/"complete.json",dict(n=len(raw),sha=digest(body),unique_arms=sum(len(r["branches"]) for r in raw)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("base","locked","out","collector","lease_helper","vision","gpu_lock"):p.add_argument(key,type=Path)
    p.add_argument("--gpu",type=int,default=2);p.add_argument("--yolo-port",type=int,default=17661);p.add_argument("--sam-port",type=int,default=17662)
    a=p.parse_args();leases=module(a.lease_helper,"frozen_lease");v=bootstrap(a.collector);run(a,v,leases)
