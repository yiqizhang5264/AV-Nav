"""Retrospectively flag explicit prior case mentions without altering sealed blind rows."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import re


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def build(archive,reference,registration):
    rows=json.loads(registration.read_text())['chosen'];selected={r['uid'] for r in rows};scenes=sorted({r['scene'] for r in rows});found=collections.defaultdict(list);files={}
    regex=re.compile(r'(?<![A-Za-z0-9])('+'|'.join(scenes)+r')(?::|_ep)(\d+)(?!\d)')
    for p in sorted(list(archive.glob('*.md'))+list((archive/'diagnostics').glob('*.md'))+list((archive/'named_review_20261207').glob('*.md'))):
        files[str(p)]=sha(p);uids={s+':'+e for s,e in regex.findall(p.read_text(encoding='utf8',errors='replace'))}
        for uid in uids&selected:found[uid].append(dict(kind='explicit_mention_in_existing_research_report',path=str(p)))
    files[str(reference)]=sha(reference)
    for r in json.loads(reference.read_text())['selection_rows']:
        _,_,scene,num=r['uid'].split('/');u=scene+':'+num
        if u in selected:found[u].append(dict(kind='registered_canonical_source_version_reference',path=str(reference),offset=r['offset']))
    return dict(registration_sha256=sha(registration),scope='Secondary cross-reference after frozen hash draw; no replacements. Explicit scene:episode and scene_ep syntax in top-level original and diagnostic reports plus current canonical reference cohort; abbreviated references inside prose may remain unspecified.',files=files,selected={u:found[u] for u in sorted(selected)})


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('archive',type=Path);ap.add_argument('reference',type=Path);ap.add_argument('registration',type=Path);ap.add_argument('out',type=Path);a=ap.parse_args();result=build(a.archive,a.reference,a.registration)
    if a.out.exists():
        if json.loads(a.out.read_text())!=result:raise ValueError('Earlier report references or registered input changed')
    else:
        with a.out.open('x') as f:json.dump(result,f,indent=2)
