"""Read-only trajectory audit. No inference, no access to the live worker's partial runs."""
from collections import Counter
import argparse, hashlib, json, math, os, re, subprocess, time
from pathlib import Path

ROOT=Path('/home/zyq/AV-Nav/runs')
MAIN=ROOT/'ch4_hm3dv1_name_20261228a'
STEP=re.compile(r'Step:\s*(\d+)\s*\|\s*Mode:\s*([^|\n]+?)\s*\|\s*Action:\s*(\d+)')
POLAR=re.compile(r'origin theta:\s*([0-9.eE+\-]+)\s+cur_dis_to_goal:\s*([0-9.eE+\-]+)\s*$')
def read(path):
    return json.loads(path.read_bytes())

def logs(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]

def dump(obj):
    return json.dumps(obj,separators=(',',':'),ensure_ascii=False,allow_nan=False)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def parse_log(text,obs,steps):
    moves={}
    last=0
    for m in STEP.finditer(text):
        t=int(m[1])
        if t in moves or steps[t]['action']!=int(m[3]):
            raise ValueError('duplicate or action mismatch at '+str(t))
        prefix=text[last:m.start()]
        last=m.end()
        r={'m':m[2],'a':int(m[3])}
        if 'climb stair success' in prefix.lower():
            r['sw']=True
        if r['m']=='navigate':
            match=POLAR.search(prefix)
            if match:
                theta,rho=map(float,match.groups())
                yaw=math.radians(obs[t]['yaw'])+theta
                x,y=obs[t]['xy']
                r.update(g=[x+rho*math.cos(yaw),y+rho*math.sin(yaw)],d=rho)
        moves[t]=r
    return moves

def measure(row,ref,role):
    run=Path(row['path'])
    uid=row['uid']
    ident=read(run/'identity.json')
    target=ref[uid]
    assert ident['episode_sha256']==target['canonical_sha256']
    assert uid==ident['scene']+':'+str(ident['row_index']) and ident['category']==target['target_category']
    if role=='main':
        assert int(row['global_index'])==int(target['global_index'])
        assert int(row['source_tag']=='did_not_fail')==target['baseline_success']
    launch=read(run/'launch.json')
    final=read(run/'outcome.json')
    assert final['identity']==uid and int(final['metrics']['success'])==row['success']
    assert abs(float(final['metrics']['metrics']['spl'])-row['spl'])<1.e-6
    pre=logs(run/'prefix.jsonl')
    events=logs(run/'active/events.jsonl')
    obs=[r for r in events if r['event']=='obs']
    n=len(obs)
    assert n==len(pre)==int(row['steps']) and all(r['t']==p['t']==i for i,(r,p) in enumerate(zip(obs,pre)))
    assert read(run/'birth.json')['control']=='live_from_reset'
    text=(run/'worker.log').read_text(errors='replace')
    moves=parse_log(text,obs,pre)
    guard={e['t']:e for e in events if e['event']=='native_guard'}
    overrides={e['t'] for e in events if e['event']=='override'}
    delta=[math.dist(v['g'],guard[t]['goal']) for t,v in moves.items() if 'g' in v and t in guard]
    z=[p['gps'][1] for p in pre]
    transitions=[i for i in range(1,n) if obs[i]['floor']!=obs[i-1]['floor']]
    tags=Counter(e['event'] for e in events)
    modes=Counter(v['m'] for v in moves.values())
    base=dict(uid=uid,kind=role,run=str(run),version=launch['commit'],hook=row.get('hook'),
        category=ident['category'],idx=int(target['global_index']),sha=ident['episode_sha256'],
        success=int(row['success']),original=int(target['baseline_success']),spl=row['spl'],
        distance=row['distance_to_goal'],reason=row['reason'],stop=row['stop_source'],steps=n,
        travel=row.get('travel_m'),end=pre[-1]['action'],triggers=row.get('triggers'),
        t_change=transitions,zrange=max(z)-min(z),traveled=final['metrics']['metrics'].get('traveled_stairs'),
        modes=dict(modes),overrides=len(overrides),unlogged=len(set(range(n))-set(moves)-overrides),
        overlap=len(overrides&moves.keys()),n_goal=sum('g' in v for v in moves.values()),
        check_polar=len(delta),mismatch=sum(d>1e-4 for d in delta),binding=tags['native_binding'],
        last_mode=moves.get(n-1,{}).get('m'),nav_stop=moves.get(n-1,{}).get('m')=='navigate' and pre[-1]['action']==0,
        last_nav=max((k for k,v in moves.items() if v['m']=='navigate'),default=None),
        n_cloud=sum(bool(o['native_cloud']) for o in obs),n_boxes=sum(bool(o['boxes']) for o in obs))
    traces=[]
    if transitions or max(z)-min(z)>.8 or modes['climb_stair_initialize'] or tags['native_binding'] or 'climb stair success' in text.lower():
        for i,o in enumerate(obs):
            v=dict(t=i,h=round(z[i],5),cloud=bool(o['native_cloud']),floor=o['floor'],
                   box=len(o['boxes']),phase=o['phase'],xy=o['xy'],**moves.get(i,dict(m='override' if i in overrides else 'unknown',a=pre[i]['action'])))
            if i in overrides:
                v['override']=True
            if i in guard:
                v['preview']=guard[i]['goal']
                v['guard']=guard[i].get('reason')
            traces.append(v)
        for e in events:
            i=e.get('t',-1)
            if not 0<=i<n:
                continue
            k=e['event']
            if k=='native_binding':
                traces[i]['ids']=e['live_ids']
                traces[i]['writes']=[q.get('result') for q in e['queries']]
            elif k=='native_bound':
                traces[i]['votes']=e.get('votes')
            elif any(w in k for w in ('switch','reconcile','handback','revok','negative','floor_evidence','confirmed','relink','joint_certificate','stop_approved')):
                traces[i].setdefault('signals',[]).append(k)
    return base,traces

def verified_probes():
    for d in sorted(ROOT.glob('ch4_*')):
        if not re.search(r'202(612(2[7-9]|3[01])|7010[12])[a-z]$',d.name) or d==MAIN:
            continue
        for p in sorted(d.glob('episodes/*/*/attempt_*/verified.json')):
            x=read(p)
            if x.get('path')==str(p.parent/'run') and x.get('uid'):
                yield x

def audit(out,first,end,probes):
    out=Path(out).resolve()
    if out.parent!=ROOT or not out.name.startswith('ch4_night_'):
        raise ValueError(out)
    out.mkdir()
    ref=read(MAIN/'comparison_reference.json')
    rows=read(MAIN/'carryover.json')+[json.loads(v) for v in (MAIN/'results.jsonl').read_bytes().splitlines() if v.endswith(b'}')]
    rows=rows[first:end]
    if end is not None:
        assert len(rows)==end-first
    assert len({r['uid'] for r in rows})==len(rows)
    assert sum(x['baseline_success'] for x in ref.values())==1290 and len(ref)==2000
    sources=[('main',x) for x in rows]
    if probes:
        known={x['path'] for x in rows}
        for x in verified_probes():
            if x['path'] not in known:
                known.add(x['path'])
                sources.append(('probe',x))
    manifest=dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        start=time.time(),first=first,end=first+len(rows),main=len(rows),runs=len(sources),
        uids_sha=digest(dump([(r['uid'],r.get('action_sha256'),r['path'])for r in rows]).encode()),
        ref_sha=digest((MAIN/'comparison_reference.json').read_bytes()))
    (out/'manifest.json').write_text(dump(manifest))
    print(manifest,flush=True)
    n=0
    with (out/'index.jsonl').open('x') as index,(out/'trace.jsonl').open('x') as data,(out/'missing.jsonl').open('x') as missing:
        for j,(role,r) in enumerate(sources):
            try:
                b,tr=measure(r,ref,role)
                a=dump(b)
                detail=dump(dict(uid=b['uid'],run=b['run'],steps=tr)) if tr else None
            except Exception as exc:
                import traceback
                missing.write(dump(dict(uid=r['uid'],run=r['path'],role=role,error=traceback.format_exc()[-430:]))+'\n')
            else:
                index.write(a+'\n')
                if detail:
                    data.write(detail+'\n')
                n+=1
            if j%100==0:
                print(j+1,n,flush=True)
                for h in (missing,index,data):
                    h.flush()
            time.sleep(.012)
    (out/'done.json').write_text(dump(dict(completed=n,seen=len(sources),timestamp=time.time())))
    print('done',n,len(sources),flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('out')
    cli.add_argument('--first',type=int,default=0)
    cli.add_argument('--end',type=int)
    cli.add_argument('--probes',action='store_true')
    args=cli.parse_args()
    audit(args.out,args.first,args.end,args.probes)
