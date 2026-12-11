"""Bind a normal policy trajectory to real RGB-D before counterfactual camera measurements."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import source_views as v


def tensor_sha(value):
    a = v.np.ascontiguousarray(value)
    h = hashlib.sha256(str((a.dtype.str, a.shape)).encode())
    h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def get_observations(sim, ep):
    native = sim.get_sensor_observations()
    sensors = SimpleNamespace(get_agent_state=sim.get_agent(0).get_state)
    owner = SimpleNamespace(_sim=sensors, _dimensionality=3)
    owner._quat_to_xy_heading = HeadingSensor._quat_to_xy_heading.__get__(owner)
    pos = EpisodicGPSSensor.get_observation(owner, None, ep)
    heading = EpisodicCompassSensor.get_observation(owner, None, ep)
    z = native["depth"].clip(.5, 5)
    frame = v.rgb_only(native)
    data = dict(rgb=frame[None], depth=((z-.5)/4.5)[None,...,None],
                gps=pos[None], compass=heading[None])
    return {k:tensor_sha(a) for k,a in data.items()}, pos.tolist(), float(heading[0]), frame


def step(sim, act):
    if act in (1,2,3):
        sim.step(act)
    elif act in (4,5):
        for camera in sim.get_agent(0)._sensors.values():
            node = camera.node
            node.rotation = node.rotation * mn.Quaternion.rotation(mn.Deg(30 if act==4 else -30), mn.Vector3.x_axis())
    elif act != 0:
        raise ValueError("Unsupported native action")


def direct_control(depth, mask):
    yy,xx=v.np.where(mask & v.np.isfinite(depth) & (depth>=.5) & (depth<=5))
    if not len(xx):
        return {"direct_aim": []}
    z=depth[yy,xx]
    fx=320 / v.np.tan(v.np.deg2rad(79/2))
    bearing=v.np.rad2deg(v.np.arctan2(v.np.median((xx-320)*z/fx), v.np.median(z)))
    turns=int(v.np.rint(bearing/30))
    return {"direct_aim": [2 if turns<0 else 3]*abs(turns)+[1]}


def read(path):
    return json.loads(path.read_bytes())


def trial(a, man, attempt):
    launch=read(attempt/"launch.json")
    identity=read(attempt/"identity.json")
    record=read(attempt/"record.json")
    if launch["arm"] not in ("one_frontier","baseline") or identity["split"]!="train":
        raise ValueError("Only ordinary registered training episodes are eligible")
    row=next(r for r in man["pilot"] if r["row_sha256"]==record["row_sha256"] and r["fold"]=="fit")
    asset=next(x for x in man["inventory"] if x["scene"]==row["scene"] and x["fold"]=="fit")
    with gzip.open(row["source"],"rt") as f:
        dataset=json.load(f)
    ep=dataset["episodes"][row["row_index"]]
    v.check(v.sha(json.dumps(ep,sort_keys=True).encode())==row["row_sha256"] and row["row_index"]==identity["row_index"],"Wrong source row")
    tags=SimpleNamespace(**ep)
    prefix=[json.loads(l) for l in (attempt/"prefix.jsonl").read_bytes().splitlines()]
    pattern=r"Step: (\d+) \| Mode: ([^|]+) \| Action: (\d+)"
    modes={int(t):(m,int(act)) for t,m,act in re.findall(pattern,(attempt/"worker.log").read_text(errors="replace"))}
    v.check([int(s["t"]) for s in prefix]==list(range(len(prefix))) and len(prefix)==record["action_count"] and all(modes[s["t"]][1]==s["action"] for s in prefix),"Policy action references incomplete")
    reviews=[json.loads(l)["t"] for l in (attempt/"draws.jsonl").read_bytes().splitlines()] if (attempt/"draws.jsonl").exists() else []
    v.check(len(reviews)==record["review_calls"],"Incomplete review trace")
    out=a.out/(row["scene"]+"_"+str(row["row_index"]))
    out.mkdir()
    ctl=dict(row_sha256=row["row_sha256"],scene=row["scene"],row_index=row["row_index"],source_arm=record["arm"],attempt=str(attempt),
             mode_source="worker.log; retained only ordinary explore; prior or same-step Qwen globally disqualifies",
             native_mesh="Configured 0.18m radius/0.88m height Habitat default mesh", n_policy_steps=len(prefix),
             prefix_sha256=v.sha((attempt/"prefix.jsonl").read_bytes()), reviews=reviews)
    audit=[]; candidate=None; first_error=None
    v.wait_for_memory(a.gpu,6144)
    sim=v.build_sim(asset,a.gpu,policy_mesh=True)
    detector=v.Services(a)
    try:
        v.set_start(sim.get_agent(0),ep)
        pitch=0
        for s in prefix:
            t=s["t"]; mode,act=modes[t]
            curr,pos,heading,frame=get_observations(sim,tags)
            same={k:curr[k]==value for k,value in s["pre"].items()}
            distance=float(v.np.linalg.norm(v.np.asarray(pos)[[0,2]]))
            entry=dict(t=t,mode=mode,action=act,match=same,displacement=distance,gps=pos,yaw=heading,cam_pitch_deg=pitch)
            audit.append(entry)
            if not all(same.values()):
                first_error=dict(t=t,got=curr,expected=s["pre"],gps_actual=pos,gps_expected=s["gps"])
                break
            if mode=="explore" and distance>=.5 and not any(step_t<=t for step_t in reviews) and candidate is None:
                _,boxes=detector.target_boxes(frame,row["category"]); entry["target_boxes"]=boxes
                if boxes:
                    candidate=dict(t=t,action=act,heading=heading,displacement=distance,pitch=pitch,
                                   rgb_sha256=v.sha(frame.tobytes()),boxes=boxes)
            step(sim,act)
            pitch += 30*(int(act==4)-int(act==5))
        ctl.update(hash_rows=audit,first_mismatch=first_error,candidate=candidate)
        v.dump(out/"binding.json",ctl)
        if candidate is None or candidate["pitch"] or candidate["action"] not in (1,2,3):
            empty=dict(scene=row["scene"],row_index=row["row_index"],row_sha256=row["row_sha256"],category=row["category"],
                        acquired=False,branches={},prefix=[],status="no_bound_eligible_cue" if candidate is None else "unsupported_gaze_or_action")
            v.dump(out/"result.json",empty)
            return empty
        # Replay in exact recorded order, reparsing all four sensor streams again at the selected instant.
        v.set_start(sim.get_agent(0),ep)
        for s in prefix[:candidate["t"]]:
            step(sim,s["action"])
        actual,_,_,frame=get_observations(sim,tags)
        v.check(actual==prefix[candidate["t"]]["pre"],"Second replay differs from the actual policy inputs")
        encoded,boxes=detector.target_boxes(frame,row["category"])
        v.check(boxes==candidate["boxes"],"Detection service not repeatable on same input")
        key=Path(ep["scene_id"]).name+"_"+row["category"]
        goals=[g for g in dataset["goals_by_category"][key] if g.get("view_points")]
        labels=v.sem.semantic_table(Path(asset["assets"]["semantic_labels"]["path"]))
        mapping=v.sem.goal_mapping(sim.semantic_scene,labels,goals,row["category"])
        v.check(mapping["aligned"],"Runtime semantics mapping mismatch")
        legal=[g["semantic_id"] for g in mapping["goals"]]
        ordinary={1:"forward",2:"left",3:"right"}[candidate["action"]]
        state=dict(scene=row["scene"],row_index=row["row_index"],category=row["category"],source=row["source"],raw_episode_id=row["raw_episode_id"],
                   row_sha256=row["row_sha256"],acquired=True,branches={},prefix=[dict(t=candidate["t"],target_boxes=boxes,rgb_sha256=candidate["rgb_sha256"])],
                   ordinary_next=ordinary,policy_step=candidate["t"])
        result=v.capture_cue(sim,state,out,row,detector,legal,True,encoded,boxes,controls=direct_control)
        next_t=candidate["t"]+1
        if next_t<len(prefix):
            import cv2
            im=cv2.cvtColor(cv2.imread(str(out/(ordinary+".png"))),cv2.COLOR_BGR2RGB)
            depth=v.np.load(out/(ordinary+".npz"))["depth"]
            comparison={"rgb":tensor_sha(im[None]),"depth":tensor_sha(((depth.clip(.5,5)-.5)/4.5)[None,...,None])}
            match={k:comparison[k]==prefix[next_t]["pre"][k] for k in comparison}
            v.dump(out/"ordinary_next_check.json",dict(next_t=next_t,match=match))
            v.check(all(match.values()),"Ordinary next camera did not reproduce actual t+1")
        return result
    finally:
        sim.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--attempt",type=Path,action="append",required=True)
    p.add_argument("--gpu",type=int,default=2)
    p.add_argument("--yolo-port",type=int,default=17661)
    p.add_argument("--sam-port",type=int,default=17662)
    a=p.parse_args()
    runtime=read(v.RESEARCH/"experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json")
    sys.path[:]=[str(v.DEPLOY),str(v.RESEARCH/"checkout/beliefmapnav_failure_research/scripts"),*filter(None,runtime["paths"])]
    import cv2,habitat_sim,magnum as mn,numpy,requests
    from habitat.tasks.nav.nav import EpisodicCompassSensor,EpisodicGPSSensor,HeadingSensor
    import probe_semantic_windows as sem
    from vlfm.vlm import server_wrapper as wire
    v.np,v.cv2,v.hs,v.requests,v.sem,v.wire=numpy,cv2,habitat_sim,requests,sem,wire
    cv2.setNumThreads(1)
    a.out.mkdir(parents=True,exist_ok=False)
    man=read(a.manifest)
    attempts=[read(p/"record.json") for p in a.attempt]
    samples=[next(r for r in man["pilot"] if r["row_sha256"]==m["row_sha256"] and r["fold"]=="fit") for m in attempts]
    v.check(len({r["row_sha256"] for r in samples})==len(samples),"Duplicate registered policy starts")
    v.dump(a.out/"protocol.json",dict(samples=samples,extended=True,manifest_sha256=v.sha(a.manifest.read_bytes()),folds=["fit"],attempts=list(map(str,a.attempt)),
           code=subprocess.check_output(["git","-C",str(Path(__file__).parent),"rev-parse","HEAD"],text=True).strip(),
           criterion="First complete four-sensor-bound non-stair explore mode; XZ displacement >=0.5m, current and all prior Qwen calls absent, target box present; no GT use. Unsupported pitch or next action is a censored cue. Direct uses source-mask median 3D ray, nearest 30deg turn, then 0.25m. Ordinary uses exactly the recorded next action."))
    with (a.out/"outcomes.jsonl").open("x",buffering=1) as f:
        for attempt in a.attempt:
            r=trial(a,man,attempt)
            f.write(json.dumps(r,allow_nan=False)+"\n")
    v.dump(a.out/"complete.json",dict(n=len(a.attempt)))
