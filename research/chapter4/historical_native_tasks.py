"""Trace native instance-map evidence, Qwen outcomes, original task state transitions and official terminal metrics."""
import argparse
import ast
from collections import Counter
import csv
import hashlib
import itertools
import json
from pathlib import Path
import re


REG_SHA="27bdfe73584d9ea11053cba9a60bb9885eb2eb9588784b2124ff9554015c3e8b"
ACTION=re.compile(r"Step:\s*(\d+)\s*\|\s*Mode:\s*([^|]+?)\s*\|\s*Action:\s*(\d+)")
HAVE=re.compile(r"have the target object\?\s*(True|False)")
VQA=re.compile(r"answer (nomal|choose):\s*(.*)",re.I)


def read(p):return json.loads(p.read_bytes())


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def span(p,start,end):
    with p.open(encoding="utf-8",errors="replace") as f:
        return [(i,s.rstrip()) for i,s in enumerate(itertools.islice(f,start-1,end),start)]


def vqa_parser(path):
    src=path.read_text(encoding="utf8");tree=ast.parse(src)
    func=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="parse_vqa_binary_answer")
    env={"re":re};exec(compile(ast.Module(body=[func],type_ignores=[]),str(path),"exec"),env)
    return env[func.name]


def step_events(block,t,mode,action,lf,parse):
    events=[];block=[(i,s.strip()) for i,s in block];j=0
    while j<len(block):
        line,s=block[j]
        def add(what,**other):events.append(dict(t=t,lf=line,ev=what,**other))
        q=VQA.fullmatch(s)
        if q:
            ans=q[2];end=line
            for l,more in block[j+1:]:
                if any(more.startswith(k) for k in ["ignore the detection","update the object","have the target","Unparseable VQA","object_idx:", "origin theta:","[","Error in ","self.","check has ","answer nomal:","answer choose:"]):break
                ans+="\n"+more;end=l
            try:value=parse(ans)
            except ValueError:value="unparseable"
            add("qwen",kind=q[1],decision=value,last_lf=end,response_sha=hashlib.sha256(ans.encode()).hexdigest())
        elif s in ("update the object map","update the object_map"):add("object_update_announced")
        elif HAVE.fullmatch(s):add("object_cloud_nonempty" if HAVE.fullmatch(s)[1]=="True" else "object_cloud_empty")
        elif s=="ignore the detection":add("rejected_detection")
        elif s=="invalid navigation goal, explore":add("invalidated_goal")
        elif s=="Reached edge of map, stopping.":add("edge_stop_message")
        if s.startswith("cur_dis_to_goal:"):add("distance_to_policy_point",meters=float(s.split(":")[1].strip()))
        j+=1
    return events


def extract(reg,master,ref,trajectory):
    uid,t0=reg["uid"],reg["t"];d=master;path=Path(d["stdout_path"])
    policy=Path(d["source_root"])/"vlfm/policy/base_objectnav_policy.py"
    if sha(policy)!=d["policy_sha256"] or d["policy_sha256_basis"]!="suite_manifest":raise ValueError("No original policy SHA match")
    seq=trajectory["actions"];first=int(d["stdout_start_line"]);end=int(d["stdout_stats_line"])
    log=span(path,first,end);pending=[];actions=[];events=[];parser=vqa_parser(policy)
    for lf,raw in log:
        m=ACTION.fullmatch(raw.strip())
        if not m:pending.append((lf,raw));continue
        t=int(m[1]);mode=m[2];act=int(m[3])
        if t!=len(actions) or [mode,act]!=seq[t]:raise ValueError("Native actions mismatch")
        parsed=step_events(pending,t,mode,act,lf,parser);events.extend(parsed);pending=[]
        actions.append(dict(t=t,lf=lf,mode=mode,action=act))
    if len(actions)!=int(d["action_print_count"]):raise ValueError("Incomplete action span")
    final_path=Path(d["final_result_path"]);base=int(d["result_start_line"]);text=span(final_path,base,base+2)
    reason=text[1][1].split("failure reason: ",1)[1];metrics=ast.literal_eval(text[2][1].split("episode stats:",1)[1].strip())
    if reason!=d["failure_reason"] or metrics!=json.loads(d["metrics_json"]) or int(metrics["success"])!=int(d["success"]):raise ValueError("Original result mismatch")
    if abs(float(d["expected_yaw"])-metrics["start_yaw"])>.001:raise ValueError("Original yaw mismatch")
    if int(re.search(r"out of (\d+)\)",text[0][1])[1])!=int(d["run_ordinal"]):raise ValueError("Wrong final record ordinal")
    sr=trajectory["observations"][str(t0)]
    legal=sorted(sr["detections"][0]["legal"],key=lambda x:x["purity"],reverse=True)
    dominant=legal[0] if legal and legal[0]["purity"]>.5 else None
    imgs=[json.loads(l) for l in Path(ref["image_frame_manifest"]).read_bytes().splitlines()]
    if sha(Path(ref["image_frame_manifest"]))!=ref["image_manifest_sha256"]:raise ValueError("Image source mismatch")
    nav=[z for z in actions if z["mode"]=="navigate"]
    stops=[z for z in actions if z["action"]==0]
    def group(kind):return [z for z in events if z["ev"]==kind]
    def first_event(items):return next(iter(items),None)
    def next_event(items):return next((z for z in items if z["t"]>=t0),None)
    unique=set([t0,actions[-1]["t"]])
    for arr in (group("object_cloud_nonempty"),group("qwen"),nav,stops):
        if first_event(arr):unique.add(first_event(arr)["t"])
        if next_event(arr):unique.add(next_event(arr)["t"])
    images={}
    for t in sorted(unique):
        f=Path(d["image_dir"])/(str(t)+".jpg")
        if sha(f)!=imgs[t]["sha256"]:raise ValueError("Evidence image changed")
        images[t]=dict(path=str(f),sha=imgs[t]["sha256"])
    observed=[]
    for ts,obs in trajectory["observations"].items():
        t=int(ts)
        if t<t0:continue
        for box in obs.get("detections",[]):
            if box["confidence"]<.8:continue
            match=next((z for z in box["legal"] if z["mask_iou"]>=.5),None)
            if match is not None:observed.append(dict(t=t,instance=match["instance"],score=box["confidence"],iou=match["mask_iou"]))
    transitions=[z for i,z in enumerate(actions) if i==0 or z["mode"]!=actions[i-1]["mode"]]
    yes=[z for z in group("qwen") if z["decision"]=="yes"]
    by={"cloud":group("object_cloud_nonempty"),"qwen_yes":yes,"qwen":group("qwen"),"navigate":nav,"stop":stops}
    firsts={k:dict(first=first_event(v),since_cue=next_event(v),prior=sum(x["t"]<t0 for x in v)) for k,v in by.items()}
    terminal=dict(t=actions[-1]["t"],action=actions[-1]["action"],mode=actions[-1]["mode"],final_lines=[base,base+2],
          success=int(metrics["success"]),spl=metrics["spl"],distance_to_goal_m=metrics["distance_to_goal"],stop_called=metrics["stop_called"],
          class_cloud_nonempty=metrics["target_detected"],reason=reason)
    return dict(uid=uid,cue_t=t0,category=d["target_category"],cue_role=sr["top_role"],cue_evaluated_owner=dominant,
        first_events=firsts,terminal=terminal,mode_changes=transitions,events=events,actions_at_stop=stops,
        next_replayed_strong_any=next(iter(observed),None),
        next_replayed_strong_same=next((z for z in observed if dominant and z["instance"]==dominant["instance"]),None),
        evaluated_observed_after_cue=sum(int(t)>=t0 and "detections" in o for t,o in trajectory["observations"].items()),
        extent="Native logs cover complete episode. Offline YOLO covers ordinary frames and their next 6 actions; its first later strict match is conditional on those observed times.",
        evidence=dict(stdout=str(path),stdout_inclusive=[first,end],sha_segment=hashlib.sha256("\n".join(s for _,s in log).encode()).hexdigest(),
                      final_result=str(final_path),identity_basis=d["identity_basis"],dataset_row_sha=d["dataset_row_sha256"],
                      ordinal=int(d["run_ordinal"]),policy=str(policy),policy_sha=sha(policy),terminal_goal_mapping=trajectory["goal_map"],
                      object_map_path=str(policy.parents[1]/"mapping/object_point_cloud_map.py"),object_map_sha=sha(policy.parents[1]/"mapping/object_point_cloud_map.py"),images=images))


def main(a):
    if sha(a.registration)!=REG_SHA:raise ValueError("Native task registration changed")
    rows={q["episode_uid"]:q for q in csv.DictReader(a.master.open(encoding="utf-8-sig"))}
    refs={q["uid"]:q for q in read(a.independent)["entries"]}
    out=[]
    for event in read(a.registration)["sources"]:
        uid=event["uid"];out.append(extract(event,rows[uid],refs[uid],read(a.survey/uid.replace(":","_")/"trajectory.json")))
    with a.output.open("x") as f:json.dump(dict(registration_sha=REG_SHA,implementation=sha(Path(__file__)),rows=out,
        interpretation="Class-level has_object=True in historical stdout is a direct positive cloud observation. Its semantic instance identity is not serialized. An update announcement alone does not guarantee insertion, especially when masks are too offset. No logged confirmation means not observed; terminal target_detected and actual navigate/STOP are separate evidence."),f,indent=2,allow_nan=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("registration","master","independent","survey","output"):p.add_argument(k,type=Path)
    main(p.parse_args())
