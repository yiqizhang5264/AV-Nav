"""Offline field-of-view audit of a known HM3D mesh, independent of the online box.

No rendering, simulator imports or policy callbacks. Run after the trajectory is
frozen. A different mesh requires an independently verified reference manifest.
The extent of a full mesh includes occluded surfaces and says nothing about
external occlusion, identity association, semantic confirmation, or reachability.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


# Data provenance for the existing export only. No view, track or action labels.
REFERENCE = dict(
    scene='p53SfW6mjZe', instance=561, category='sofa',
    episode_sha256='2d374308637a96fc3cc39c53e42055cf3b9cada949d83d0f5b1264f4e261c998',
    shard_sha256='0ec2b96c1d1c048f1ffd1f24a10c97872ace7b6688cdc9f98c51e06527a87fc2',
    vertices_sha256='f5410ba6bb5289aaa28e7a6449fafb53a236cdbc1b86fff7363cf2eadd84f270',
    glb='023fca378d9ae3b98f08b5dbde5bfe6b7598f3f0e3946d63caf65d2584f77cd3',
    txt='04d4f2f96bdfd6d5fc07d93c89a23b370da54d8db75519ebeb5b6e287ac6a62f',
)


def require(test, reason):
    if not test:
        raise ValueError(reason)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def project(vertices, origin, yaw, pitch, camera):
    # Habitat pinhole with square pixels. Robot axes are forward, left, up.
    a, b = np.radians([yaw, pitch])
    front = np.array([np.cos(a), np.sin(a), 0.])
    right = np.array([np.sin(a), -np.cos(a), 0.])
    world_up = np.array([0., 0., 1.])
    forward = front*np.cos(b) + world_up*np.sin(b)
    down = front*np.sin(b) - world_up*np.cos(b)
    x, y, z = ((vertices-origin) @ np.column_stack((right, down, forward))).T
    w, h = camera['width'], camera['height']
    f = w/(2*np.tan(np.radians(camera['hfov']/2)))
    in_front = z > 1.e-8
    u, v = w/2 + f*x[in_front]/z[in_front], h/2 + f*y[in_front]/z[in_front]
    # Continuous image boundaries, not inclusive raster pixel indices.
    edges = np.array([u < 0, u > w, v < 0, v > h])
    inside = int((~edges.any(axis=0)).sum())
    box = [float(u.min()),float(v.min()),float(u.max()),float(v.max())] if len(u) else None
    return dict(mesh_xyxy_px=box, mesh_fits=inside == len(vertices),
                outside=len(vertices)-inside, behind=int((~in_front).sum()),
                outside_LRTB=edges.sum(axis=1).tolist(), depth_m=[float(z.min()),float(z.max())])


def audit(run, sem, mesh, reference=REFERENCE):
    hashes = {}

    def data(path, lines=False):
        raw = path.read_bytes()
        hashes[str(path)] = digest(raw)
        return [json.loads(line) for line in raw.splitlines()] if lines else json.loads(raw)

    ident, gt, obj = data(run/'identity.json'), data(sem), data(mesh)
    capture = data(run/'executed.json')
    uid = ident['scene'] + ':' + str(ident['row_index'])
    require(all(ident[k] == reference[k] for k in ('scene','category','episode_sha256','shard_sha256')),
            'reference episode mismatch')
    require(gt['reference_only'] and gt['exit_code'] == 0 and gt['dataset'] == ident['shard_sha256']
            and gt['uid'] == uid == capture['uid'], 'semantic replay mismatch')
    sid = reference['instance']
    require(gt['goal_mapping']['aligned'] and any(
        g['semantic_id'] == sid and g['dataset_object_category'] == ident['category']
        for g in gt['goal_mapping']['goals']), 'instance is not an aligned goal')
    sources = {Path(k).name:v for k,v in obj['sources'].items()}
    for ext in ('glb','txt'):
        require(sources.get(ident['scene']+'.semantic.'+ext) == reference[ext], 'mesh origin mismatch')
    vertices = np.asarray(obj['vertices'], dtype='<f8')
    require(vertices.ndim == 2 and vertices.shape[1] == 3 and np.isfinite(vertices).all()
            and digest(vertices.tobytes()) == reference['vertices_sha256'], 'mesh mismatch')
    rot = Rotation.from_quat(ident['start_rotation']).as_matrix()
    vertices = (vertices-ident['start_position']) @ np.column_stack((-rot[:,2],-rot[:,0],rot[:,1]))
    camera = gt['camera']
    require(camera['sensor_subtype']=='PINHOLE' and camera['position'][::2] == [0.,0.]
            and camera['orientation'] == [0.,0.,0.], 'unsupported camera extrinsics')
    prefix, events = [data(run/name,True) for name in ('prefix.jsonl','active/events.jsonl')]
    for name in ('prefix.jsonl','active/events.jsonl'):
        matched = [v for k,v in gt['inputs'].items() if k.replace(chr(92),'/').endswith('/'+name)]
        require(matched == [hashes[str(run/name)]], 'replay digest mismatch for '+name)
    obs = [s for s in events if s['event']=='obs']
    actions = [v['action'] for v in prefix]
    require(len(prefix) == gt['steps'] == capture['steps'] and
            [v['t'] for v in prefix] == [v['t'] for v in obs] == list(range(len(prefix))) and
            capture['actions'] == actions and digest(bytes(actions)) == capture['executed_sha256'] and
            (actions[-1]==0 or len(actions)==500) and 0 not in actions[:-1], 'incomplete action trace')
    labels = {v['t']:v for v in gt['rows']}
    records = []
    for event in events:
        if event['event'] != 'exposure':
            continue
        t = event['t']
        step, state, row = prefix[t], obs[t], labels[t]
        name = event['name']
        require(Path(name).name == name and row['rgb_exact'], 'invalid RGB reference')
        with Image.open(run/'active'/(name+'.png')) as pic:
            pixels = np.asarray(pic)[None]
        require(pixels.shape == (1,camera['height'],camera['width'],3) and
                digest(str((pixels.dtype.str,pixels.shape)).encode()+pixels.tobytes()) == step['pre']['rgb'],
                f'changed frame t{t}')
        gps = np.asarray(step['gps'])
        xyz = np.array([-gps[2],-gps[0],gps[1]+camera['position'][1]])
        require(all(np.linalg.norm(xyz[:2]-xy) < .001 for xy in (state['xy'],event['actual'])),
                f'exposure position mismatch t{t}')
        v = project(vertices,xyz,state['yaw'],state['pitch'],camera)
        instance = next((i for i in row['goal_instances'] if i['sid']==sid),None)
        records.append(dict(t=t, slot=event['slot'], name=name, origin=xyz.tolist(),
                            yaw=state['yaw'],pitch=state['pitch'],rgb_sha256=step['pre']['rgb'],
                            visible_instance=instance, take_check=event['check']['valid'],
                            box_at_capture=(event['projected'] or {}).get('bbox'), **v))
    require(records, 'no exposures to audit')
    return dict(reference_only=True,uid=uid,reference=reference,inputs=hashes,camera=camera,
                action_sha256=capture['executed_sha256'],vertices=len(vertices),rows=records,
                code_sha256=digest(Path(__file__).read_bytes()),command=sys.argv)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run','sem','mesh','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--manifest',type=Path)
    args = parser.parse_args()
    doc = audit(args.run,args.sem,args.mesh,json.loads(args.manifest.read_bytes()) if args.manifest else REFERENCE)
    with args.out.open('x',encoding='utf8') as fp:
        json.dump(doc,fp,indent=2,allow_nan=False)
    for rec in doc['rows']:
        print(rec['name'],rec['outside'],rec['mesh_xyxy_px'])
