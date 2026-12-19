"""Post-decision HM3D audit for two consecutive proposals. No code or data flows back to the policy."""
from pathlib import Path
import sys
import json
import math
import hashlib
import numpy as np
from PIL import Image
from ch4_assoc_env import check, load, save, sha
from ch4_sector_live import continue_track, ReviewBudget


def lines(p):
    return [json.loads(v) for v in p.read_bytes().splitlines(keepends=True) if v.endswith(b'\n')]


def freeze(run, out):
    events = lines(run/'active/events.jsonl')
    a,b = [e for e in events if e['event']=='trigger'][:2]
    t,u = a['t'],b['t']
    exposures = [e for e in events if t<=e['t']<u and e['event']=='exposure']
    prefix = lines(run/'prefix.jsonl')[:u+1]
    check(len(prefix)==u+1 and not any(z['action']==0 for z in prefix),'short or terminated prefix')
    out.mkdir(exist_ok=False)
    (out/'active').mkdir()
    save(out/'identity.json', load(run/'identity.json'))
    for f in ['prefix.jsonl','active/events.jsonl']:
        data = b''.join(v for v in (run/f).read_bytes().splitlines(keepends=True) if v.endswith(b'\n') and json.loads(v)['t']<=u)
        (out/f).write_bytes(data)
    moves=[z['action'] for z in prefix]
    steps=sorted({t,u,*[e['t'] for e in exposures]})
    plan={f't{i}':moves[t:i] for i in steps}
    for e in exposures:
        if not e['check']['valid']:
            # Diagnostic only. Retain the camera position and pitch, vary yaw by one legal action.
            for label,act in [('R',3),('L',2)]:
                plan[f"t{e['t']}_{label}"]=moves[t:e['t']]+[act]
    save(out/'plan.json',dict(t=t, branches=plan))


def analyze(run,out):
    for f in ['prefix.jsonl','active/events.jsonl']:
        check((run/f).read_bytes().startswith((out/f).read_bytes()), 'audit input changed')
    data = load(out/'poses/results.json')
    e = lines(out/'active/events.jsonl')
    a,b = [v for v in e if v['event']=='trigger'][:2]
    t,u = a['t'], b['t']
    obs = {v['t']:v for v in e if v['event']=='obs'}
    h = [v for v in e if v['event']=='return_to_native' and t<=v['t']<u][-1]
    last = [v for v in e if v['event']=='proposal' and t<=v['t']<u][-1]
    check(all(v['floor']==obs[t]['floor'] for i,v in obs.items() if t<=i<=u),'floor change')
    check(not any(v['event']=='update' or (v['event']=='envelope' and v.get('geometry'))
                  for v in e if last['t']<v['t']<u),'center not frozen at final plan')
    center = last['geometry']['center']
    r=ReviewBudget(a['track'],set(map(tuple,a['lineage'])),center,obs[h['t']]['xy'],h['t'],last['rid'])
    signals={v['t']:v['info'] for v in e if v['event']=='signal'}
    def cand(i):
        return signals[i]['candidates'][signals[i]['index']]
    track,reason=continue_track({'a':r},cand(u),obs[u]['xy'],u)
    check(track is None and reason is None and a['track']!=b['track'],'different trigger logic')
    outrows={}
    prefix=lines(out/'prefix.jsonl')
    for name,z in data['branches'].items():
        i=int(name[1:].split('_')[0])
        row=dict(pixels=z['target_pixels'],edges=z['edge_pixels_LRTB'],bounds=z['bbox_xyxy_inclusive'],
             side_check=z['sides_LR'],yaw=z['actual']['yaw_deg'],pitch=z['actual']['pitch_deg'])
        if '_' not in name:
            check(z['rgb_hash']==prefix[i]['pre']['rgb'],'RGB mismatch')
            if i in [t,u]:
                folder = run/'active/signal'/Path(signals[i]['folder']).name
                with Image.open(folder/'current.png') as raw, Image.open(folder/'annotation.png') as ann:
                    rgb = np.array(raw)
                    check(sha(str((rgb.dtype.str,rgb[None].shape)).encode()+rgb.tobytes())==z['rgb_hash'],'input RGB')
                    changed = (rgb!=np.array(ann)).any(axis=2)
                    check(np.all(np.array(ann)[changed]==[255,0,255]),'wrong contour')
                with np.load(out/'poses/offline_instances'/(name+'.npz')) as labels:
                    gt = labels['labels']
                l,y,w,k=cand(i)['box']
                for tag,vals in [('box',gt[y:k,l:w]),('changed_contour',gt[changed])]:
                    keys,num=np.unique(vals,return_counts=True)
                    row[tag]=dict(n=int(vals.size),target=int((vals==data['instance']).sum()),
                        top=sorted([(int(n),int(s),z['visible_categories'].get(str(s))) for n,s in zip(num,keys)],reverse=True)[:5])
        outrows[name]=row
    result=dict(instance=data['instance'], first=t, next=u, previous_center=center, next_center=cand(u)['center'],
        elapsed=u-r.t, xy_change=math.dist(r.xy,obs[u]['xy']), center_gap=math.dist(center,cand(u)['center']),
        history_overlap=sorted(r.boxes.intersection(map(tuple,cand(u)['associated_boxes']))), previous_round=r.rounds,
        return_reason=h['reason'], proposed_track=b['track'], diagnostics=outrows,
        rule='branch association before any round-limit check', motion='original at tN, one yaw step only in suffixes R or L')
    save(out/'identity_audit.json',result)
    for k,v in outrows.items():
        print(k,v['pixels'],v['edges'],[j['near'] for j in v['side_check']],v.get('changed_contour',''))


if __name__=='__main__':
    (freeze if sys.argv[1]=='freeze' else analyze)(Path(sys.argv[2]),Path(sys.argv[3]))
