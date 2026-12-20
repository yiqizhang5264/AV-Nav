"""Oracle diagnostic of the discrete camera poses at a logged failed exposure.
This does not simulate motion, model occlusion or propose a navigable stand."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import ch4_guard_audit_mesh as mesh


def sweep(run,sem,vertices):
    doc=mesh.audit(run,sem,vertices)
    ident=json.loads((run/'identity.json').read_bytes())
    points=np.array(json.loads(vertices.read_bytes())['vertices'])
    rotation=Rotation.from_quat(ident['start_rotation']).as_matrix()
    points=(points-ident['start_position']) @ np.column_stack((-rotation[:,2],-rotation[:,0],rotation[:,1]))
    attempts={e['name']:e for e in map(json.loads,(run/'active/events.jsonl').read_bytes().splitlines())
              if e['event']=='exposure'}
    result=[]
    for row in doc['rows']:
        if row['take_check']:
            continue
        origin=np.array(row['origin'])
        planned=np.r_[attempts[row['name']]['goal'],origin[2]]
        for kind,xyz in [('actual',origin),('planned',planned)]:
            poses=[dict(yaw=y,pitch=p,**mesh.project(points,xyz,y,p,doc['camera']))
                   for y in range(-150,181,30) for p in (0,-30,30,-60,60)]
            result.append(dict(t=row['t'],slot=row['slot'],kind=kind,xyz=xyz.tolist(),
                    fits=sum(s['mesh_fits'] for s in poses),poses=sorted(poses,key=lambda x:x['outside'])))
    return dict(reference_only=True,inputs=doc['inputs'],camera=doc['camera'],rows=result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('run','sem','vertices','out'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    answer=sweep(args.run,args.sem,args.vertices)
    with args.out.open('x',encoding='utf8') as f:
        json.dump(answer,f,indent=1,allow_nan=False)
    for v in answer['rows']:
        print(v['t'],v['kind'],v['fits'],len(v['poses']),v['poses'][0])
