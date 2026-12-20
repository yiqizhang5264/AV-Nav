"""Identity preflight for targeted historical cases. No inference or seed changes."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re

TAGS=('bad_stop_true_positive','false_negative')


def require(test,error):
    if not test:
        raise ValueError(error)


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return [r for r in csv.DictReader(f) if r['failure_reason'] in TAGS]


def inventory(root,rows):
    found={}
    for tag in TAGS:
        for f in (root/tag).rglob('*.mp4'):
            m=re.match(r'([a-zA-Z0-9]+)_ep([0-9]+)_',f.name)
            require(m,f.name)
            key=m[1]+':'+str(int(m[2]))
            require(key not in found,'duplicated video '+key)
            found[key]=(tag,digest(f),f.stat().st_size)
    require(set(found)=={r['episode_uid'] for r in rows},'roster mismatch')
    for r in rows:
        require(found[r['episode_uid']]==(r['failure_reason'],r['primary_sha256'],int(r['primary_bytes'])),r['episode_uid'])


def pilot(rows,exclude):
    # One sample per nonempty (historical tag, category) stratum. Seek different
    # scenes without replacement. Never read scores, steps, detection or recovery.
    by=defaultdict(list)
    for r in rows:
        if r['episode_uid'] not in exclude:
            by[r['failure_reason'],r['target_category']].append(r)
    def tie(r):
        return hashlib.sha256(('ch4-ready-v1/'+r['episode_uid']).encode()).hexdigest()
    best={}
    for key,group in by.items():
        d=best[key]={}
        for r in sorted(group,key=tie):
            d.setdefault(r['scene_id'],r['episode_uid'])
    owners={}
    def assign(k,seen):
        for scene in best[k]:
            if scene in seen:
                continue
            seen.add(scene)
            if scene not in owners or assign(owners[scene],seen):
                owners[scene]=k
                return True
        return False
    for k in sorted(best,key=lambda k:(len(best[k]),k)):
        assign(k,set())
    choice={k:best[k][s] for s,k in owners.items()}
    return {choice.get(k,next(iter(opts.values()))) for k,opts in best.items()}


def check_server(rows,specs):
    from ch4_single_env import load_harness
    sp=load_harness()
    policy=sp.digest(sp.POLICY/'vlfm/policy/base_objectnav_policy.py')
    runtime=sp.digest(sp.HIST)
    manifest=sp.digest(sp.REF/'source_manifest.json')
    cache={}
    for r in rows:
        scene,n=r['scene_id'],int(r['episode_id'])
        uid=r['episode_uid']
        path=specs/f"{int(r['global_index']):04d}.json"
        s=json.loads(path.read_bytes())
        expected=dict(scene=scene,row_index=n,category=r['target_category'],split='val',
                      row_sha256=r['dataset_row_sha256'],seed=100,step_budget=500,initial_fork=None,
                      policy_sha256=policy,runtime_sha256=runtime,source_manifest_sha256=manifest)
        for name,value in expected.items():
            require(name in s and s[name]==value,uid+' spec '+name)
        content=sp.POLICY/'data/datasets/objectnav/hm3d/v1/val/content'/(scene+'.json.gz')
        if scene not in cache:
            cache[scene]=(sp.read_gzip(content),digest(content))
        data,shard_sha=cache[scene]
        ep=data['episodes'][n]
        require(shard_sha==s['shard_sha256'] and sp.canonical(ep)==s['canonical_episode_sha256'],uid+' raw')
        require(ep['object_category']==s['category'] and ep['scene_id']==r['dataset_scene_path'],uid+' target')
        for field in ['start_position','start_rotation']:
            require(ep[field]==json.loads(r[field+'_json']),uid+' '+field)
        p=sp.POLICY/'data/scene_datasets'/ep['scene_id']
        require(p.stat().st_size>0 and p.with_suffix('.navmesh').stat().st_size>0,uid+' scene')
        goals=data['goals_by_category'][p.name+'_'+s['category']]
        require(any(g['view_points'] for g in goals),uid+' views')
        r.update(spec_sha256=digest(path),active_policy_sha256=policy,canonical_sha256=s['canonical_episode_sha256'],
                 shard_sha256=shard_sha,policy_diff=int(policy!=r['policy_sha256']))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--specs',type=Path)
    mode.add_argument('--videos',type=Path)
    parser.add_argument('--exclude-pilot',action='append',default=[])
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    a=parser.parse_args()
    rows=sorted(read_csv(a.source),key=lambda r:int(r['global_index']))
    for key in ['episode_uid','global_index']:
        require(len(rows)==len(set(r[key] for r in rows))>0,'empty or duplicate '+key)
    for r in rows:
        require(float(r['success'])==0 and r['episode_uid']==r['scene_id']+':'+str(int(r['episode_id'])),r['episode_uid'])
    shortlist=pilot(rows,set(a.exclude_pilot))
    keys=['episode_uid','failure_reason','target_category','global_index','dataset_row_sha256','policy_sha256']
    if a.videos:
        inventory(a.videos,rows)
    else:
        check_server(rows,a.specs)
        keys+=['policy_diff','active_policy_sha256','spec_sha256','canonical_sha256','shard_sha256']
    queue=[dict(pilot=int(r['episode_uid'] in shortlist),spec=f"{int(r['global_index']):04d}.json",
                **{k:r[k] for k in keys}) for r in rows]
    a.output.mkdir(exist_ok=False,parents=True)
    with (a.output/'roster.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(queue[0]))
        w.writeheader()
        w.writerows(queue)
    result=dict(source_sha256=digest(a.source),script_sha256=digest(Path(__file__)),
                roster_sha256=digest(a.output/'roster.csv'),count=len(rows),
                scenes=len(set(r['scene_id'] for r in rows)),tags=dict(Counter(r['failure_reason'] for r in rows)),
                categories=dict(Counter(r['target_category'] for r in rows)),
                mismatched_policies=[r['episode_uid'] for r in rows if r.get('policy_diff')] if a.specs else None,
                pilot=sorted(shortlist),excluded_from_pilot=sorted(a.exclude_pilot))
    (a.output/'audit.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':
    main()
