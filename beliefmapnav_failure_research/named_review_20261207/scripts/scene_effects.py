"""Descriptive paired SR differences with entire validation scenes as resampling units."""
import csv
import gzip
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def main():
    with (ROOT.parent/'aggregates/group_statistics.csv').open() as f:
        denom={r['scene_id']:int(r['episodes']) for r in csv.DictReader(f) if r['grouping']=='scene_id'}
    with gzip.open(ROOT/'geometry/revocations.jsonl.gz','rt') as f:records=list(map(json.loads,f))
    scenes=sorted(denom);n=np.array([denom[s] for s in scenes])
    rng=np.random.default_rng(20261207)
    draws=rng.integers(0,len(n),size=(10000,len(n)))
    out={}
    for method in ['immediate_stop','former_aim_servo','bounded_oracle','bounded_oracle_or_continue']:
        net=np.zeros(len(scenes),dtype=int)
        for r in records:
            src=int(r['original']['success']);scene=r['uid'].split(':')[0]
            key='bounded_oracle' if method=='bounded_oracle_or_continue' else method
            dst=int(r['controls'][key]['success'])
            if method=='bounded_oracle_or_continue' and not r['oracle_found']:dst=src
            net[scenes.index(scene)]+=dst-src
        values=100*net[draws].sum(axis=1)/n[draws].sum(axis=1)
        loo=100*(net.sum()-net)/(n.sum()-n)
        out[method]=dict(delta_sr_pp=net.sum()*100/int(n.sum()),bootstrap95_pp=np.quantile(values,[.025,.975]).tolist(),
                         omit_one_scene_range_pp=[float(loo.min()),float(loo.max())],by_scene=dict(zip(scenes,map(int,net))))
    assert int(n.sum())==2000 and len(records)==89
    with (ROOT/'scene_effects.json').open('x') as f:json.dump(dict(seed=20261207,draws=10000,scene_episode_counts=denom,policies=out),f,indent=1)


if __name__=='__main__':main()
