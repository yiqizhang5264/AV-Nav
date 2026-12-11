"""Scene-clustered, exact-stratum association between original outcome and first cue."""
import argparse
import collections
import hashlib
import json
import math
import random
from pathlib import Path


def stat(counts):
    overlap=0.;effect=0.;retained=[0,0];hits=[0,0];cells=0
    for groups in counts.values():
        n0,h0=groups[0];n1,h1=groups[1]
        if n0==0 or n1==0:continue
        w=n0*n1/(n0+n1);overlap+=w;effect+=w*(h1/n1-h0/n0);cells+=1
        for s,(n,h) in enumerate(groups):retained[s]+=n;hits[s]+=h
    return dict(difference=effect/overlap if overlap else None,weight=overlap,cells=cells,retained=retained,marker_hits=hits)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('historical',type=Path);ap.add_argument('windows',type=Path);ap.add_argument('out',type=Path);a=ap.parse_args();read=lambda p:[json.loads(l) for l in p.read_text().splitlines()];src={r['historical_uid']:r for r in read(a.historical)};win=read(a.windows);assert len(src)==len(win)==2000 and set(src)=={r['uid'] for r in win}
    by=collections.defaultdict(lambda: [[0,0],[0,0]]);eligible=0;missing=0
    for w in win:
        if w['state']!='eligible':continue
        eligible+=1;r=src[w['uid']];p=r['historical_provenance'];d=r['source_geodesic_m'];
        if d is None or not math.isfinite(d):missing+=1;continue
        distance_bin=0 if d<5 else 1 if d<10 else 2
        vkey=(p['source_group'],p['adapter_commit_recorded'],p['policy_sha256'],p['policy_sha256_inferred'])
        key=(r['scene'],r['category'],distance_bin,vkey);s=int(w['success']);indicator=int(w['windows']['6']['marker_step'] is not None);by[key][s][0]+=1;by[key][s][1]+=indicator
    scene_ids=sorted({k[0] for k in by});per_scene={s:stat({k:v for k,v in by.items() if k[0]==s}) for s in scene_ids};main_est=stat(by);rng=random.Random(20261212);boot=[]
    for i in range(5000):
        chosen=rng.choices(scene_ids,k=len(scene_ids));zs=[per_scene[s] for s in chosen if per_scene[s]['weight']];den=sum(x['weight'] for x in zs)
        if den:boot.append(sum(x['weight']*x['difference'] for x in zs)/den)
    boot.sort();sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();result=dict(primary_horizon=6,source_sha256=sha(a.historical),windows_sha256=sha(a.windows),eligible=eligible,missing_source_distance=missing,stratum='physical scene, release class, release distance (<5,[5,10),>=10 m), source group, recorded adapter/policy and inferred policy SHA',weight='n_failure*n_success/(n_failure+n_success)',contrast='probability of first native candidate marker among eventual successes minus eventual failures',estimate=main_est,cluster_bootstrap_seed=20261212,percentile_95_interval=[boot[int(.025*(len(boot)-1))],boot[int(.975*(len(boot)-1))]],n_boot=len(boot),scene_estimates=per_scene)
    with a.out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)


if __name__=='__main__':main()
