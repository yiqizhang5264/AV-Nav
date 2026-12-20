"""Offline threshold sensitivity and optional Habitat-Lab stop replay.
Never calls detectors or a policy, never edits a checkout during an evaluation.
"""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path


def read(p):
    return json.loads(p.read_bytes())


def save(p, data):
    with p.open("x") as f:
        json.dump(data, f, indent=1, allow_nan=False)


def audit(root, dst):
    src = root/"diagnostics/module_events_02"
    episodes = {r["episode_uid"]:r for r in map(json.loads,open(src/"episodes.jsonl"))}
    master = {r["episode_uid"]:r for r in csv.DictReader(open(root/"data/episode_master_index.csv"))}
    legacy = root.parent
    hashes = []
    for folder in ["c9800d0", "c9800d0-gpu0-vqa-v2-fa7d56b"]:
        code = (legacy/folder/"vlfm/policy/base_objectnav_policy.py").read_bytes()
        assert b"cur_dis_to_goal <= 0.6 or np.abs(cur_dis_to_goal - self.min_distance_xy) < 0.1" in code
        hashes.append(hashlib.sha256(code).hexdigest())
    seen, changes, issues = set(), [], []
    with gzip.open(src/"timeline.jsonl.gz") as f:
        for r in map(json.loads,f):
            uid = r["episode_uid"]
            assert uid not in seen
            seen.add(uid)
            meta = episodes[uid]
            old = int(meta["success"])
            tail = r['rows'][-1]
            assert int(tail['action']==0 and tail['distance_m']<.1) == old
            for t,x in enumerate(r["rows"]):
                assert x['policy_step']==t
                if x['mode'] != 'navigate':
                    continue
                ds = [float(e['value']) for e in x['events'] if e['event']=='goal_xy_m']
                if len(ds)!=1 or (ds[0]<=.6 and x['action']!=0):
                    issues.append([uid,t,ds,x["action"]])
                    continue
                d = ds[0]
                if .6<d<=.7 and x['action']!=0:
                    assert x['action']==1
                    changes.append(dict(uid=uid,target=meta["target_category"],t=t,
                        line=x['action_line'],d_obj=d,d_view=x["distance_m"],
                        old=old,new=int(x['distance_m']<.1),saved_actions=len(r['rows'])-t-1,
                        known_version=master[uid]["policy_sha256"] in hashes))
                    break
    assert seen == set(episodes) == set(master)
    with (dst/"changes.csv").open("x") as f:
        writer=csv.DictWriter(f,fieldnames=changes[0].keys())
        writer.writeheader()
        writer.writerows(changes)
    def stats(rows):
        return dict(changed=len(rows),transitions=Counter(str(x["old"])+"->"+str(x["new"]) for x in rows),
                    saved_actions=sum(x["saved_actions"] for x in rows))
    doc = dict(timeline=str(src), evaluated=len(seen), original=sum(int(v["success"]) for v in episodes.values()),
               hashes=hashes, known_versions=sum(x["policy_sha256"] in hashes for x in master.values()),
               issues=issues, all_changes=stats(changes), known=stats([c for c in changes if c['known_version']]),
               per_class={cl:stats([c for c in changes if c['target']==cl]) for cl in set(r["target"] for r in changes)})
    save(dst/"summary.json",doc)
    print(str(doc)[:1650])


def sensor_hash(rgb):
    raw=rgb[None]
    return hashlib.sha256(str((raw.dtype.str,raw.shape)).encode()+raw.tobytes()).hexdigest()


def replay(root,p,dst):
    runtime=read(root/"experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json")
    sys.path[:] = list(filter(None,runtime['paths']))
    import habitat
    from omegaconf import OmegaConf
    import numpy as np
    import habitat_sim
    ident=read(p/'identity.json')
    cfg=OmegaConf.load(p/'hydra/.hydra/config.yaml')
    h=cfg.habitat
    h.simulator.agents_order=list(h.simulator.agents)
    h.dataset.scenes_dir=str((p/'workspace'/h.dataset.scenes_dir).resolve())
    for key in ('frontier_exploration_map','traveled_stairs'):
        del h.task.measurements[key]
    for key in ('base_explorer','frontier_sensor'):
        del h.task.lab_sensors[key]
    assert h.task.measurements.distance_to_goal.distance_to=="VIEW_POINTS"
    assert h.task.measurements.success.success_distance==.1
    dataset=habitat.make_dataset(h.dataset.type,config=h.dataset)
    ep=dataset.episodes[ident['row_index']]
    assert ep.object_category==ident['category'] and ident['scene'] in ep.scene_id
    assert np.allclose(ep.start_position,ident['start_position'])
    assert np.allclose(ep.start_rotation,ident['start_rotation'])
    dataset.episodes=[ep]
    trace=list(map(json.loads,(p/"prefix.jsonl").open()))
    log=(p/'worker.log').read_text(errors='replace')
    goals={}
    for m in re.finditer(r'cur_dis_to_goal:\s*([\d.eE+\-]+)\s*Step: (\d+) \| Mode: navigate \| Action: (\d+)',log):
        d,t,a=m.groups()
        assert int(a)==trace[int(t)]['action']
        goals[int(t)]=float(d)
    assert len(goals)==log.count("cur_dis_to_goal:")
    change=next(t for t,d in goals.items() if .6<d<=.7 and trace[t]["action"]==1)
    print('first divergence',change,flush=True)
    summary={}
    with habitat.Env(config=cfg,dataset=dataset) as env:
        for name,limit in [('recorded',len(trace)-1),('threshold070',change)]:
            obs=env.reset()
            tail=[]
            for t in range(limit+1):
                assert not env.episode_over
                assert sensor_hash(obs["rgb"])==trace[t]['pre']['rgb'],t
                a=trace[t]['action']
                if name=='threshold070' and t==change:
                    assert .6<goals[t]<=.7 and a==1
                    a=0
                if t>=limit-5:
                    tail.append(dict(t=t,goal=goals.get(t),act=a,d_view=float(env.get_metrics()['distance_to_goal'])))
                obs=env.step(a)
            assert a==0 and env.episode_over
            terminal={k:float(x) for k,x in env.get_metrics().items()}
            print(name,terminal,flush=True)
            if name=="recorded":
                actual=read(p/"outcome.json")['metrics']['metrics']
                for metric in ("distance_to_goal","success","spl"):
                    assert abs(terminal[metric]-actual[metric])<1e-5
            summary[name]=dict(terminal=terminal,tail=tail,rgb_matched=limit+1)
    save(dst/'lab.json',dict(source=str(p),ident=ident,version=habitat_sim.__version__,results=summary))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("--replay",type=Path)
    a=p.parse_args()
    a.dst.mkdir(parents=True)
    save(a.dst/"meta.json",dict(args=sys.argv,revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))
    if a.replay:
        replay(a.root,a.replay,a.dst)
    else:
        audit(a.root,a.dst)

