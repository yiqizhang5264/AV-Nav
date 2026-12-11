"""Track both candidate sites across natural target changes, using original gain glyphs and stdout."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    return [json.loads(l) for l in p.read_bytes().splitlines()]


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main(archive,original,observations,decoder,out):
    sys.path.insert(0,str(decoder))
    from frontier_pose_pair import decode,nearby
    import cv2
    cv2.setNumThreads(1)
    mapping={e['uid']:e for e in read(original)['entries']}
    windows={e['uid']:{r['policy_step']:r for r in e['steps']} for e in rows(archive/'windows.jsonl')}
    earlier=read(archive/'same_view.json')['rows']
    spans={e['uid']:e['stalled_intervals'] for e in read(archive/'context.json')['per_episode']}
    pairs=defaultdict(set);steps=defaultdict(set);raw={}
    for e in earlier:
        uid=e['uid'];vis=windows[uid]
        for r in e['same_views']:
            if r['target_displacement_m'] is not None and r['target_displacement_m']>=1 and r['gap']<=12:
                pairs[uid,r['previous_t'],r['t']].add('exact_camera_revisit')
        for s in spans[uid]:
            for t in range(s['t0']+1,s['t1']+1):
                a,b=vis[t-1]['ring'],vis[t]['ring']
                if a and b and a['verified'] and b['verified'] and math.dist(a['center'],b['center'])/20>=1:
                    pairs[uid,t-1,t].add('adjacent_change_in_strict_stall')
        raw[uid]=read(observations/uid.replace(':','_')/'trajectory.json').get('observations',{})
    for uid,x,y in pairs:steps[uid].update(range(x,y+1))
    requests=defaultdict(list)
    for uid,ts in steps.items():
        entry=mapping[uid];actions=rows(Path(entry['actions_jsonl']))
        for t in ts:
            requests[entry['stdout_path']].append((actions[t-1]['stdout_lf']+1 if t else actions[t]['stdout_lf'],actions[t]['stdout_lf'],uid,t))
    logs=defaultdict(list)
    patterns=['Suppressed cyclic frontier.','All frontiers are cyclic. Just choosing the closest one.','Might stop, change to move forward.']
    for path,spanslf in requests.items():
        spanslf.sort()
        with Path(path).open(errors='replace') as stream:
            j=0
            for n,line in enumerate(stream,1):
                while j<len(spanslf) and n>spanslf[j][1]:j+=1
                if j>=len(spanslf):break
                lo,hi,uid,t=spanslf[j]
                if n<lo:continue
                for pat in patterns:
                    if pat in line:logs[uid,t].append(dict(line=n,text=pat))
    result=[]
    for (uid,t,u),groups in sorted(pairs.items()):
        seq=windows[uid];a=seq[t];b=seq[u]
        centers=[a['ring']['center'],b['ring']['center']]
        checked=[]
        for step in (t,u):
            file=Path(mapping[uid]['image_dir'])/f'{step}.jpg'
            if sha(file)!=seq[step]['sha']:raise ValueError((uid,step,'image drift'))
            panel=cv2.imread(str(file))[:,4433:5433]
            markers=[decode(panel,nearby(*c,1),'frontier') for c in centers]
            checked.append([dict(yaw=m['degrees'],error=m['error'],margin=m['margin'],verified=m['verified']) for m in markers])
        sig=lambda f:(f['rgb_sha'],f['depth_sha'])
        seen={sig(f) for k,f in raw[uid].items() if int(k)<=t}
        optical=[raw[uid].get(str(i)) for i in range(t+1,u+1)]
        no_new=all(f and sig(f) in seen for f in optical)
        result.append(dict(uid=uid,previous=t,current=u,tags=sorted(groups),centers=centers,distance_m=math.dist(*centers)/20,
                           all_intermediate_ordinary=all(i in seq for i in range(t,u+1)),observations_known=all(f is not None for f in optical),
                           no_new_rgbd_since_previous=no_new,method_scores=checked,
                           four_verified=all(m['verified'] for row in checked for m in row),
                           selected_markers_verified=checked[0][0]['verified'] and checked[1][1]['verified'],
                           suppressions_at_new_step=logs.get((uid,u),[]),
                           suppressions_between=[dict(t=i,events=logs[uid,i]) for i in range(t+1,u+1) if (uid,i) in logs]))
    totals={}
    for tag in ['exact_camera_revisit','adjacent_change_in_strict_stall']:
        g=[r for r in result if tag in r['tags']];known=[r for r in g if r['four_verified']]
        totals[tag]=dict(changes=len(g),selected_pair_verified=sum(r['selected_markers_verified'] for r in g),
                         both_scored_both_frames=len(known),all_ordinary=sum(r['all_intermediate_ordinary'] for r in g),
                         no_new_optical=sum(r['no_new_rgbd_since_previous'] for r in g),
                         both_persist_and_no_new_rgbd=sum(r['no_new_rgbd_since_previous'] and r['all_intermediate_ordinary'] for r in known),
                         reported_at_new=dict(Counter(ev['text'] for r in g for ev in r['suppressions_at_new_step'])))
    with out.open('x') as f:
        json.dump(dict(rows=result,summary=totals,inputs={str(p):sha(p) for p in [original,archive/'same_view.json',archive/'context.json',archive/'windows.jsonl',decoder/'frontier_pose_pair.py',Path(__file__)]},
               interpretation='A scored glyph is drawn only for a current frontier whose coordinate belongs to gain_dict. Exact-position tolerance is 1 pixel (5 cm). Unverified glyphs do not establish absence. All gains, complete route ordering, competing objective scores and RNG states remain unobserved.'),f,indent=2)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['archive','original','observations','decoder','out']:p.add_argument(n,type=Path)
    a=p.parse_args();main(a.archive,a.original,a.observations,a.decoder,a.out)
