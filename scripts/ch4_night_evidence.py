"""Offline only. Episode and successful controls are not online inputs."""
from collections import Counter,defaultdict
import math, json, hashlib,gzip,csv
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.spatial.transform import Rotation
from ch4_night_floor import read,logs,dump,digest,ROOT

def change(rows,t):
    if rows[t].get('sw'):
        return 'reported'
    if rows[t-1]['m']=='climb_stair_initialize':
        return 'forced'
    return 'index_only'

def native(z):
    return z['m']=='navigate' and not z.get('override')

def stages(v,rows):
    # Adding a newly discovered basement at index zero can compensate the
    # signed floor change within the very same native call.
    return [i for i in range(1,len(rows)) if rows[i].get('sw') or
            (rows[i-1]['m']=='climb_stair_initialize' and
             (i in v['t_change'] or any(z['m']=='initialize' for z in rows[i:i+4])))]

def xy_seen(g,o,base,pad=5):
    # Project a candidate XY into a frustum without assuming the surface height.
    if not o['boxes']:
        return []
    a,b=math.radians(o['yaw']),math.radians(o['pitch'])
    dx,dy=g[0]-o['xy'][0],g[1]-o['xy'][1]
    x=dx*math.cos(a)+dy*math.sin(a)
    y=dx*math.sin(a)-dy*math.cos(a)
    if x<=0:
        return []
    f=320/math.tan(math.radians(79/2))
    intervals=[]
    for box,_ in o['boxes']:
        l,t,r,bottom=box
        bounds=[]
        for v in (t-pad,bottom+pad):
            q=(v-240)/f
            if math.cos(b)+q*math.sin(b)<=1.e-5:
                return [(o['t'],-100.,100.)]
            h=x*(math.sin(b)-q*math.cos(b))/(math.cos(b)+q*math.sin(b))
            bounds.append(h)
        ds=[x*math.cos(b)+h*math.sin(b) for h in bounds]
        if max(ds)<.48 or min(ds)>5.02 or min(ds)<=0:
            continue
        us=[320+f*y/d for d in ds]
        if min(us)>r+pad or max(us)<l-pad:
            continue
        intervals.append((o['t'],base+.88+min(bounds),base+.88+max(bounds)))
    return intervals

@lru_cache(maxsize=22)
def shard(path,sha):
    raw=Path(path).read_bytes()
    assert digest(raw)==sha
    doc=json.loads(gzip.decompress(raw))
    return doc['goals_by_category']

def truth(path):
    i=read(path/'identity.json')
    a=shard(i['shard'],i['shard_sha256'])
    g=a[i['scene']+'.basis.glb_'+i['category']]
    r=Rotation.from_quat(i['start_rotation']).as_matrix()
    axes=np.column_stack((-r[:,2],-r[:,0],r[:,1]))
    views=[v['agent_state']['position'] for obj in g for v in obj['view_points']]
    return (np.asarray(views)-i['start_position'])@axes

def localize(z,views):
    same=np.abs(views[:,2]-z['h'])
    distances=np.linalg.norm(views[:,:2]-z['g'],axis=1)
    d=np.linalg.norm(views-np.r_[z['xy'],z['h']],axis=1)
    return dict(minview=round(float(d.min()),4),
                closest_z=round(float(views[distances.argmin(),2]),4),
                gap_z=round(float(same.min()),4),
                same_floor_min=round(float(distances[same<=.30].min()),4) if np.any(same<=.30) else None)

def describe(v,s):
    path=Path(v['run'])
    switches=stages(v,s)
    cloudless=0
    summary=dict(switches=switches,continuity=[],natives=[],retained=[],episodes=[])
    if not switches:
        return summary
    source=None
    hist=defaultdict(list)
    views=None
    for j,t in enumerate(switches):
        end=switches[j+1] if j+1<len(switches) else len(s)
        if not (s[t]['cloud'] and s[t-1]['cloud']):
            continue
        summary['continuity'].append(t)
        start=t-1
        while start>0 and s[start-1]['cloud']:
            start-=1
        u=t
        while u<end and s[u]['cloud']:
            u+=1
        prev=[(z['t'],z['g']) for z in s[start:t] if native(z) and 'g'in z]
        decisions=[z for z in s[t:u] if native(z)]
        if not decisions:
            continue
        summary['natives'].append(t)
        if source is None:
            source=[o for o in logs(path/'active/events.jsonl') if o['event']=='obs']
            views=truth(path)
        def anywrite(z):
            return (any(x=='yes' for x in (z.get('votes')or {}).values()) or
                    any(x in ('committed','reused') for x in z.get('writes',[])) or
                    any(x.startswith(('switched','handback_accepted','reconciliation_accepted')) for x in z.get('signals',[])))
        history=[o for o in source[start:t] if o['boxes']]
        prev_seen=max([o['t'] for o in history],default=None)
        actions=[]
        for z in decisions:
            if 'g' not in z:continue
            i=z['t']
            knew=s[t:i+1]
            oldgoal=[w for w,g in prev if math.dist(z['g'],g)<=1e-4]
            newbox=any(y['box'] for y in knew)
            writes=any(anywrite(y) for y in knew)
            autonomous=not any(y.get('override') for y in knew)
            source_before=[k for o in history for k in xy_seen(z['g'],o,s[o['t']]['h'])]
            source_after=[k for o in source[t:i+1] for k in xy_seen(z['g'],o,s[o['t']]['h'])]
            inherited=not newbox and not writes and autonomous
            exact=bool(oldgoal)
            lo=min((k[1] for k in source_before),default=None)
            hi=max((k[2] for k in source_before),default=None)
            lower=hi is not None and hi<z['h']-.08
            actions.append(dict(t=i,goal=z['g'],d=z['d'],action=z['a'],h=z['h'],lastsame=oldgoal[-1] if exact else None,
                     inherited=inherited,exact=exact,boxes=newbox,writes=writes,autonomous=autonomous,
                     old_compatible=sorted(set(k[0] for k in source_before)),new_compatible=sorted(set(k[0] for k in source_after)),
                     lo=lo,hi=hi,below=lower,**localize(z,views)))
        if any(a['exact'] or a['inherited'] for a in actions):
            summary['retained'].append(t)
        summary['episodes'].append(dict(t=t,end=u,start=start,kind=change(s,t),origin_h=s[start]['h'],switch_h=s[t]['h'],
                prior=prev_seen,prev_nav=len(prev),nav=len(decisions),first=decisions[0]['t'],last=decisions[-1]['t'],
                ids=s[t].get('ids'),actions=actions))
    return summary

def simple(m):
    seq=[a for e in m['episodes'] for a in e['actions']]
    def flags(ok):
        return bool(any(ok(a) for a in seq))
    return dict(mapped=bool(m['switches']),cloud=bool(m['continuity']),nav=bool(m['natives']),
        kept=bool(m['retained']),inherited=flags(lambda a:a['inherited']),exact=flags(lambda a:a['exact']),
        old_below=flags(lambda a:a['below'] and a['inherited']),
        new_below=flags(lambda a:a['below'] and a['exact'] and not a['new_compatible']),
        same_stop=flags(lambda a:a['action']==0 and (a['exact'] or a['inherited'])),
        clean_stop=flags(lambda a:a['action']==0 and a['inherited']),
        low_stop=flags(lambda a:a['action']==0 and (a['inherited'] or a['exact']) and a['below'] and not a['new_compatible']))

def run(root,out):
    assert (root/'done.json').is_file()
    out.mkdir()
    cohort=logs(root/'index.jsonl')
    row={r['run']:r for r in cohort}
    summary={r['run']:simple(dict(switches=[],continuity=[],natives=[],retained=[],episodes=[])) for r in cohort}
    with (out/'evidence.jsonl').open('x')as report,(root/'trace.jsonl').open('rb')as f:
        for line in f:
            tr=json.loads(line)
            v=row[tr['run']]
            m=describe(v,tr['steps'])
            if m['switches']:
                report.write(dump(dict(**v,**m))+'\n')
                summary[v['run']]=simple(m)
    with (out/'classified.jsonl').open('x')as f:
        for r in cohort:
            f.write(dump(dict(**r,**summary[r['run']]))+'\n')
    for role in ('main','probe'):
        group=[r for r in cohort if r['kind']==role]
        print(role,len(group))
        for k in next(iter(summary.values()),{}):
            a=[r for r in group if summary[r['run']][k]]
            print(k,len(a),Counter((r['original'],r['success']) for r in a))

if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]),Path(sys.argv[2]))
