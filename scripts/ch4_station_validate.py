"""Post-terminal verification of a conditional station trace. No policy callbacks."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

from ch4_assoc_env import Lab, setup, load, save, digest, sha, check
from ch4_guard_rebuild import camera
from ch4_key_view import key_check
from ch4_sector_live import shot_data


def validate(root, run, branch, out):
    result=load(branch/'result.json')
    check(result['called_stop'] and result['over'],'requires a completed STOP')
    active=branch/'active'
    events=list(map(json.loads,(active/'events.jsonl').read_bytes().splitlines()))
    obs={e['t']:e for e in events if e['event']=='obs'}
    shot=next(e for e in events if e['event']=='exposure' and e['check']['valid'])
    t0,t1=result['fork'],shot['t']
    receipt=load(branch/'qwen_001.json')
    request=next(e for e in events if e['event']=='semantic_request')
    check(receipt['request_sha']==request['request_sha'] and
          receipt['images']==[digest(active/(shot['name']+'.png'))],'wrong review input')
    with np.load(active/f'view_{t1}.npz') as snap:
        source,f=snap['pre'],float(snap['f'])
        history=snap['history']
    setup(root,run,out)
    from vlfm.utils.geometry_utils import xyz_yaw_pitch_roll_to_extrinsic as transform
    lab=Lab(run,out)
    rows=[]
    try:
        origin=float(lab.obs['gps'][1])
        lab.replay(t0)
        for t,action in enumerate(result['branch_actions'],t0):
            row=obs[t]
            rgb=shot_data(lab.obs['rgb'])
            frame=camera(lab.obs,row,origin,transform)
            if t==t0:check(sha(rgb)==digest(active/'fork.png'),'fork RGB')
            if t<=t1 and math.dist(row['xy'],shot['actual'])<.001:
                (out/f't{t}.png').write_bytes(rgb)
                view=key_check(frame,source,f)
                rows.append(dict(t=t,yaw=row['yaw'],pitch=row['pitch'],boxes=row['boxes'],
                                 visible=view['in_frame'],support=view['supported'],valid=view['valid']))
            if t==t1:
                check(sha(rgb)==receipt['images'][0],'RGB disagrees with Qwen')
                for k in ('in_frame','supported','valid','horizontal','bands','sides'):
                    check(view[k]==shot['check'][k],'changed '+k)
                updated=key_check(frame,history,f)
            lab.execute(action,'replay')
        final=lab.report()
        check(final['actions_sha']==result['actions_sha'] and final['collisions']==result['collisions']
              and final['called_stop'] and all(abs(final['metrics'][k]-v)<1.e-6
              for k,v in result['metrics'].items()),'terminal mismatch')
        save(out/'audit.json',dict(source=digest(branch/'result.json'),photos=rows,
             reviewed_sha=receipt['images'][0],action_sha=final['actions_sha'],
             metrics=final['metrics'],legacy_updated=updated['legacy'],verified=True))
    finally:
        lab.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','run','branch','out'):
        p.add_argument(name,type=lambda x:Path(x).resolve())
    validate(**vars(p.parse_args()))
