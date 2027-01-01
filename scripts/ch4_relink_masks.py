"""Re-extract masks under the same standalone vision interpreter as the client used.
Run with the pinned vlfm interpreter. No interacton with any running services.
"""
import sys
import hashlib
import json
from pathlib import Path

root=Path(sys.argv[1]).resolve()
read=lambda p:json.loads(p.read_bytes())
check=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
old=Path(read(root/'rebuild.json')['source_run'])
specs=[]
for directory,sha in read(old/'single_env.json')['service_snapshots'].items():
    path=Path(directory)/'plan.json'
    if check(path)!=sha:
        raise ValueError('service provenance')
    if 'sam' in read(path)['ports']:
        specs.append(read(path)['ports']['sam'])
spec,=specs
if (check(spec['module'])!=spec['module_sha'] or check(spec['weights'])!=spec['weight_sha']
        or Path(sys.executable).resolve()!=Path(spec['cmd'][0]).resolve()):
    raise ValueError('service mismatch')
sys.path.insert(0,str(Path(spec['module']).parents[2]))
import numpy as np
import torch
from vlfm.vlm import sam,server_wrapper as codec
from ch4_reconcile import outline,digest
if check(sam.__file__)!=spec['module_sha'] or check(codec.__file__)!=read(root/'rebuild.json')['model']['codec']:
    raise ValueError('codec mismatch')
net=sam.MobileSAM(spec['weights'])
rows=[e for e in map(json.loads,(old/'active/events.jsonl').read_bytes().splitlines()) if e['event']=='obs']
masks={}
for e in rows:
    if e['boxes']:
        with np.load(root/f"t{e['t']}.npz") as a:
            rgb=a['rgb']
            pic=codec.str_to_image(codec.image_to_str(rgb,quality=90))
            ms=[net.segment_bbox(pic.copy(),bbox)>0 for bbox,_ in e['boxes']]
            print(torch.__version__,e['t'],[digest(outline(rgb,m)) for m in ms])
            masks[str(e['t'])]=np.stack(ms)
with (root/'exact_outline.npz').open('xb') as dest:
    np.savez_compressed(dest,**masks)
