"""Freeze new fit-only near/far stations without consulting policy or visibility."""
import argparse
import collections
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

from cohort_register import entry,metadata_groups,read_source
from split_audit import digest_file,rank

CATEGORIES=('bed','chair','plant','sofa','toilet','tv_monitor')
SEED='ch4-fit-near-far-20261212-v1'


def identity(scene,category,position,rotation):
    norm=math.sqrt(sum(c*c for c in rotation)); q=tuple(round(c/norm,7) for c in rotation)
    return scene,category,tuple(round(c,6) for c in position),min(q,tuple(-c for c in q))


def register(base_path,expanded_path,out):
    if out.exists():raise FileExistsError(out)
    base=json.loads(base_path.read_text()); parent=json.loads(expanded_path.read_text());fit=base['folds']['fit'];inv={r['scene']:r for r in parent['inventory']};
    if set(inv)!=set(fit) or set(fit)&(set(base['folds']['development'])|set(base['folds']['holdout'])|set(base['val_vs_history'])):raise ValueError('Fit split identity mismatch')
    prior=[r for r in base['pilot'] if r['fold']=='fit']+parent['pilot']; old={(r['scene'],r['row_index']) for r in prior}; poses={identity(r['scene'],r['category'],r['start_position'],r['start_rotation']) for r in prior}; hashes={r['row_sha256'] for r in prior}
    selected=[];missing=[];batches=[[] for _ in range(8)]
    for sj,scene in enumerate(fit):
        record=inv[scene]; episodes=read_source(record);groups=metadata_groups(episodes)
        if record['split']!='train' or record['fold']!='fit' or not record['all_assets_present']:raise ValueError('Unexpected scene or assets')
        for asset in record['assets'].values():
            if digest_file(Path(asset['path']))!=asset['sha256']:raise ValueError('Scene asset content changed')
        for cat in CATEGORIES:
            for b in (0,2):
                pool=groups[(cat,b)];tag=dict(scene=scene,category=cat,distance_bin=b,eligible_source_rows=len(pool))
                if cat not in record['goals'] or not record['goals'][cat]['oracle_eligible']:
                    missing.append(dict(**tag,reason='category_or_annotation_unavailable'));continue
                if not pool:
                    missing.append(dict(**tag,reason='empty_distance_bin'));continue
                start=int(rank(SEED,'row',scene,cat,b),16)%len(pool)
                for offset in range(len(pool)):
                    i=pool[(start+offset)%len(pool)];e=episodes[i];pose=identity(scene,cat,e['start_position'],e['start_rotation'])
                    if (scene,i) in old or pose in poses:continue
                    row=entry('fit',record,i,e)
                    if row['row_sha256'] in hashes:continue
                    row.update(fold='fit',distance_bin=b,initial_geodesic=row['source_geodesic_m']);selected.append(row);batches[sj//6].append(row);old.add((scene,i));poses.add(pose);hashes.add(row['row_sha256']);break
                else:missing.append(dict(**tag,reason='old_identity_or_pose_exhaustion'))
        del episodes,groups
    with tempfile.TemporaryDirectory(prefix='.near-far-',dir=out.parent) as tmp:
        target=Path(tmp)/'sealed';target.mkdir();seals={}
        def write(name,data):
            path=target/name;path.write_text(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+'\n');seals[name]=digest_file(path)
        def manifest(rows):
            scans={r['scene'] for r in rows};return dict(schema=base['schema'],seed=SEED,origin_manifest_sha256=digest_file(base_path),expanded_manifest_sha256=digest_file(expanded_path),folds={'fit':[s for s in fit if s in scans]},pilot=rows,inventory=[inv[s] for s in fit if s in scans],eligibility='Near release geodesic below 5 m and far at least 10 m; one per scan/category/nonempty band; no policy/visibility results used.')
        write('manifest.json',manifest(selected));
        for j,rows in enumerate(batches,1):write(f'batch_{j:02d}.json',manifest(rows))
        path=target/'fit.jsonl';path.write_text(''.join(json.dumps(row,sort_keys=True)+'\n' for row in selected));seals['fit.jsonl']=digest_file(path)
        (target/'seal.json').write_text(json.dumps(dict(code_revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=Path(__file__).parent,text=True).strip(),seed=SEED,target_slots=48*6*2,rows=len(selected),scenes=len(fit),prior_skipped=len(prior),hashes=seals,batch_rows=[len(x) for x in batches],categories=collections.Counter(r['category'] for r in selected),distance_bins=collections.Counter(r['distance_bin'] for r in selected),missing_slots=missing,pose_check='position rounded 1e-6 m; unit quaternion antipodes identified, rounded 1e-7; target category and physical scene bound',source_geodesic_only=True,assets_rehashed=True),sort_keys=True,indent=2)+'\n');os.rename(target,out)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('base',type=Path);ap.add_argument('expanded',type=Path);ap.add_argument('out',type=Path);args=ap.parse_args();register(args.base,args.expanded,args.out)
