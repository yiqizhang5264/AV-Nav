"""Second pass: verify same-tick handback/vote order and censored segments by raw event line."""
import os
import sys
import time
import subprocess
from pathlib import Path

from ch4_night_floor import ROOT, read, digest
from ch4_p0value import entry,POLICIES
from ch4_p0value_audit import N,UIDS,REF,save,grade,ready
import ch4_p0value_summary as report
import json


def main(src,dst):
    assert src.parent==dst.parent==ROOT and src.name.startswith('ch4_p0value_')
    assert dst.name.startswith('ch4_p0value_checked_') and src!=dst
    assert read(src/'done.json')['count']==N
    cfg=read(src/'settings.json')
    assert cfg['source']==UIDS and cfg['reference']==REF
    assert os.nice(0)>=15 and not os.environ.get('CUDA_VISIBLE_DEVICES')
    here=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    if not dst.exists():
        dst.mkdir()
        save(dst/'settings.json',dict(cfg,first_pass=cfg['head'],head=here,verifier=sys.argv))
    assert read(dst/'settings.json')['head']==here and not (dst/'done.json').exists()
    count=0
    for i in range(1,N+1):
        f=dst/f'{i:04d}.json'
        row=read(src/f.name)
        if f.exists():
            assert read(f)['event_sha']==row['event_sha']
            continue
        if i%50==1 and not ready():
            print('yield_resources',i)
            return
        row['action_sha']=row.pop('prefix_sha')
        row['cuts_v1']=row['cuts']
        if any(d['stage']=='repair' for d in row['items']):
            base=Path(row['path'])
            raw=(base/'active/events.jsonl').read_bytes()
            assert digest(raw)==row['event_sha']
            acts=read(base/'executed.json')['actions']
            assert digest(bytes(acts))==row['action_sha']
            ev=[json.loads(s) for s in raw.splitlines() if s.strip()]
            for j,d in enumerate(row['items']):
                idx=d['line']-1
                pred,reason=entry(ev[:idx+1],idx)
                assert not reason
                # No retuning or hidden changes to any benefit, cost or budget.
                assert all(pred[k]==x for k,x in d.items() if k not in ('label','protect','defer'))
                if pred['protect']!=d['protect']:
                    assert pred['protect']=='existing_review' and not pred['defer']['protected']
                pred['label']=grade(ev,idx,pred,acts)
                row['items'][j]=pred
            count+=1
            time.sleep(.04)
        row['cuts']={p:next((j for j,d in enumerate(row['items']) if d['defer'][p]),None) for p in POLICIES}
        save(f,row)
        if i%300==0:print('seen',i,'reread',count,flush=True)
    save(dst/'done.json',dict(end=time.time(),count=N))
    report.main(dst,dst/'summary')


if __name__=='__main__':
    main(*(Path(p).resolve() for p in sys.argv[1:]))
