"""Audit accepted images after all decisions, using saved labels only."""
import csv, json, hashlib, sys
from pathlib import Path
import numpy as np


def inspect(folder):
    for f in sorted(folder.glob('trip/*/result.json')):
        rec=json.loads(f.read_bytes())
        prefix=f.parent.name
        truth=json.loads((folder/'truth'/(prefix+'.json')).read_bytes())
        assert truth['aligned'] and rec['uid']==truth['uid']
        ids=[int(row['semantic_id']) for row in truth['mapping']]
        for s in rec['accepted_provisional']:
            p=f.parent/(s['name']+'.npz')
            with np.load(p) as z:
                labels=z['labels'].reshape(480,640)
            x,y,r,b=map(int,s['bbox'])
            assert 0<=x<r<=640 and 0<=y<b<=480
            crop=labels[y:b,x:r]
            counts={k:int((crop==k).sum()) for k in ids}
            best=max(counts,key=counts.get)
            yield dict(group=folder.name,uid=rec['uid'],frame=s['name'],t=s['t'],
                       valid=s['valid'],boxpx=crop.size,frame_hit=int(np.isin(labels,ids).sum()),
                       box_hit=sum(counts.values()),top_goal=best if counts[best] else None,
                       top_px=counts[best],rgb=s['rgb_sha256'],
                       archive_sha256=hashlib.sha256(p.read_bytes()).hexdigest())


if __name__=='__main__':
    root=Path(sys.argv[1])
    rows=[r for d in [root,root/'native11'] for r in inspect(d)]
    with Path(sys.argv[2]).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
