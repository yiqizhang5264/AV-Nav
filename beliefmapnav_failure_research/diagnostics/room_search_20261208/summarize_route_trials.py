"""Join decision logs, native terminal metrics and the independent camera replay."""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def summarize(batch):
    attempts=[]
    traces={}
    arms={}
    for d in sorted(batch.glob("policy_forks*/ep*")):
        f=d/"fork.jsonl"
        if not f.is_file():
            continue
        rows=[json.loads(s) for s in f.read_text().splitlines()]
        header=rows[0]
        end=rows[-1]
        a=[r for r in rows if r["event"]=="action"]
        attempts.append(dict(directory=str(d),uid=header["uid"],arm=header["arm"],actions=len(a),
            exit_status=end.get("status"),reason=end.get("reason"),trace_sha=digest(f)))
        if end.get("status")!="natural_terminal":
            continue
        key=(header["uid"],header["arm"])
        if key in arms:
            raise ValueError(f"Multiple completed arms for {key}")
        t=header["gate"]
        traces[key]=a
        c,=[r for r in rows if r["event"]=="candidates"]
        g,=[r for r in rows if r["event"]=="camera_gate"]
        metric=d/"final_result.txt"
        m,=[ast.literal_eval(l.partition("episode stats:")[2].strip()) for l in metric.read_text().splitlines()
            if l.startswith("episode stats:")]
        reason,=[l.partition(":")[2].strip() for l in metric.read_text().splitlines() if l.startswith("failure reason:")]
        camera=batch/"camera_audit"/f"{d.parent.name}_{d.name}.json"
        cam=json.loads(camera.read_text())
        suffix=cam.pop("steps")
        if (cam["t_count"]!=len(a) or abs(cam["final_post_legal_m"]-m["distance_to_goal"])>.005 or
                cam["exact_suffix_rgb_count"]!=len(a)-t or cam["max_xy_error_m"]>.005):
            raise ValueError(f"Insufficient camera or terminal agreement for {key}")
        arms[key]=dict(directory=str(d),uid=key[0],arm=key[1],gate=t,metrics=m,actions=len(a),
            failure_reason=reason,forced_prefix_steps=sum(r["forced"] for r in a[:t]),
            native_stop_steps=[r['t'] for r in a if r['native']==0],
            applied_stop_steps=[r['t'] for r in a if r['applied']==0],
            prefix_mode_disagreements=sum(r["mode"]!=r["historic_mode"] for r in a[:t]),
            gate_mae=g["mean_absolute_error_0_255"],choice=c,
            release=[r for r in rows if r["event"]=="release"],commit_steps=len(end["committed_actions"]),
            mode_counts_after_gate=Counter(r["mode"] for r in a[t:]),
            first_live_goal_mode_step=next((r["t"] for r in a[t:] if r["mode"]=="navigate"),None),
            camera={k:v for k,v in cam.items() if k not in ["config","input"]},
            visible_frames=[dict(t=r["t"],matched_pixels=r["legal_instance_pixels"],legal_m=r["legal_m"])
                for r in suffix if r["t"]>=t and any(r["legal_instance_pixels"].values())],
            files_sha256={str(p):digest(p) for p in (metric,camera,d/"selected.json",d/"fork_launch.json",f)})
    pairs={}
    fields=["rgb_sha256","depth_sha256","robot_xy","native","applied","mode","aim"]
    for uid in sorted({k[0] for k in arms}):
        k=(uid,"original"); h=(uid,"bedroom")
        if k not in arms or h not in arms:
            continue
        c1=arms[k]["choice"]; c2=arms[h]["choice"]
        gate=arms[k]["gate"]
        x,y=traces[k],traces[h]
        pairs[uid]=dict(gate=gate,action_horizon=len(x)-gate,
            prefix_agreement={field:sum(r[field]==s[field] for r,s in zip(x[:gate],y[:gate])) for field in fields},
            prefix_native_action_differences=[r['t'] for r,s in zip(x[:gate],y[:gate]) if r['native']!=s['native']],
            gate_same_rgb=x[gate]["rgb_sha256"]==y[gate]["rgb_sha256"],
            gate_same_depth=x[gate]["depth_sha256"]==y[gate]["depth_sha256"],
            gate_same_xy=x[gate]["robot_xy"]==y[gate]["robot_xy"],
            gate_same_order=c1["route_xy"]==c2["route_xy"],
            gate_score_max_delta=max(abs(u-v) for u,v in zip(c1["route_scores"],c2["route_scores"]))
                 if c1["route_xy"]==c2["route_xy"] else None,
            first_applied_action_difference=next((r["t"] for r,s in zip(x[gate:],y[gate:])
                if r["applied"]!=s["applied"]),None))
    return dict(attempts=attempts,arms=list(arms.values()),pairs=pairs)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("batch",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument('--complete', action='store_true', help='Require both verified arms at each recorded fork')
    a=p.parse_args()
    result=summarize(a.batch.resolve())
    if a.complete:
        expected={('p53SfW6mjZe:'+uid, arm) for uid in ('50', '91') for arm in ('original','bedroom')}
        if {(arm['uid'], arm['arm']) for arm in result['arms']} != expected:
            raise ValueError('Four paired natural terminals are required')
        for uid, pair in result['pairs'].items():
            fields=('rgb_sha256','depth_sha256','robot_xy','applied')
            if any(pair['prefix_agreement'][f] != pair['gate'] for f in fields):
                raise ValueError(f'{uid} paired prefixes diverged in observations, pose, or executed actions')
    with a.out.open("x") as stream:
        json.dump(result,stream,indent=2,ensure_ascii=False)
