"""Post-hoc single-review audit on frozen Habitat poses. No policy reads these outputs."""
import argparse
import json
from pathlib import Path
import numpy as np

from ch4_assoc_env import load, save, sha, digest, check
from ch4_guard_check import Camera
import ch4_assoc_policy as policy
import ch4_live_signal as signal
import ch4_assoc as geom


def tally(ids):
    labels,counts=np.unique(ids,return_counts=True)
    return {str(int(i)):int(n) for i,n in zip(labels,counts)}


def plan(run,probe,out):
    result=load(probe/'summary.json')
    check(result['diagnostic'] and result['source']==digest(run/'active/events.jsonl'),'input mismatch')
    t=result['trigger']
    actions=load(run/'executed.json')['actions']
    steps=[t]+[s['t'] for s in result['samples'] if s['reason'] not in ('unbound_surface','arrival_rejected')]
    save(out,dict(t=t,branches={f't{u}':actions[t:u] for u in steps}))


def audit(run,frames,probe,poses):
    result=load(probe/'summary.json')
    t=result['trigger']
    truth=load(poses/'results.json')
    check(result['diagnostic'] and result['source']==digest(run/'active/events.jsonl'),'input mismatch')
    check(truth['trigger_t']==t and truth['episode_sha256']==load(run/'identity.json')['episode_sha256'],'episode')
    sid=truth['instance']
    trace=list(map(json.loads,open(run/'prefix.jsonl')))
    hashes={r['t']:r['sha256'] for r in load(frames/'rebuild.json')['frames']}
    src=next(e for e in map(json.loads,open(run/'active/events.jsonl')) if e['event']=='trigger' and e['t']==t)
    idx,=[i for step,i in src['lineage'] if step==t]
    views,labels,masks,report={},{},{},{}
    steps=[t]+[s['t'] for s in result['samples'] if s['reason'] not in ('unbound_surface','arrival_rejected')]
    for n in steps:
        k=f't{n}'
        shot=truth['branches'][k]
        f=frames/(k+'.npz')
        fgt=poses/'offline_instances'/(k+'.npz')
        check(digest(f)==hashes[n] and digest(fgt)==shot['instance_archive_sha256'],'archive hash')
        cam=Camera(f)
        rgb=cam.rgb[None]
        rgb_sha=sha(str((rgb.dtype.str,rgb.shape)).encode()+rgb.tobytes())
        check(shot['rgb_hash']==trace[n]['pre']['rgb']==rgb_sha,'wrong RGB')
        check(n==t or len(cam.boxes)==1,'ambiguous box')
        views[n]=cam.measure(idx if n==t else 0)
        with np.load(fgt) as a:
            labels[n]=a['labels']
        masks[k]=dict(counts=tally(labels[n][views[n]['mask']]),target_visible=shot['target_pixels'],
                      rgb_sha=rgb_sha,categories=shot['visible_categories'])
    for n in steps[1:]:
        k=f't{n}'
        row=load(probe/k/'probe.json')
        rec=next((e['evidence'] for e in row['events'] if e['event']=='association'),None)
        counts,points,classes,pairs={},{},{},{}
        for key,i,j in [('H__A',t,n),('A__H',n,t)]:
            s,uv=geom.direction(views[i],views[j])
            if rec and 'details' in rec:
                check(s==rec['details'][key],'changed correspondence')
            pairs[key]=uv
            x,y,u,v=uv.T
            left,right=labels[i][y,x],labels[j][v,u]
            counts[key]=dict(status=s['status'],total=len(x),both_target=int(((left==sid)&(right==sid)).sum()),
                             same_id=tally(left[left==right]))
            take=np.zeros_like(views[i]['mask'])
            take[y,x]=True
            points[key]=signal._points(tuple(views[i][a] for a in ('pose','axes','depth')),take)
            classes[key]=labels[i][take]
        doc=report[k]=dict(replay=row['reason'],directed=counts)
        # Only reconstruct an old-style cloud if both directed matches were eligible.
        if all(v['status']=='pass' for v in counts.values()):
            p=np.vstack(list(points.values()))
            _,keep=np.unique(np.rint(p/.015).astype(np.int32),axis=0,return_index=True)
            cloud=policy.shared_cloud({'H':views[t],'A':views[n]},dict(edges={'H__A':'pass'}),pairs)
            check(np.array_equal(cloud,p[keep]),'different point selection')
            doc.update(before_periphery_veto=tally(np.concatenate(list(classes.values()))[keep]),
                       cloud_points=len(keep))
    return dict(offline_only=True,instance=sid,source=result['source'],episode=truth['episode_sha256'],
                inputs=[digest(a) for a in [frames/'rebuild.json',probe/'summary.json',poses/'results.json',__file__]],
                masks=masks,reviews=report)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ['run','probe','output']:
        cli.add_argument(k,type=Path)
    cli.add_argument('--archives',type=Path,nargs=2,metavar=('FRAMES','POSES'))
    args=cli.parse_args()
    if args.archives:
        frames,poses=args.archives
        doc=audit(args.run,frames,args.probe,poses)
        save(args.output,doc)
        for name,row in doc['reviews'].items():
            print(name,row)
    else:
        plan(args.run,args.probe,args.output)
