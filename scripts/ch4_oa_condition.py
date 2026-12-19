"""Action-matched diagnostic. Preserve live perception and log all policy disagreements.

The recorded prefix contains no action at or after the release frame. Every sensor
is checked against a frozen hash before a decision. No geometry label is read.
"""
from pathlib import Path
import os
import json
import hashlib

def write_prefix(src,dest,n):
    with Path(src).open() as f:
        rows = [json.loads(next(f)) for _ in range(n+1)]
    assert [r['t'] for r in rows] == list(range(n+1))
    actions = [r['action'] for r in rows[:-1]]
    assert all(i in (1,2,3,4,5) for i in actions)
    with Path(dest).open('x') as out:
        json.dump(dict(actions=actions, pre=[r['pre'] for r in rows]),out,sort_keys=True)

def install(dst):
    from research.chapter4.paired_trace import hash_tensor
    from vlfm.policy.habitat_policies import HabitatMixin
    import torch
    import ch4_sector_live
    import ch4_oa_live
    data = Path(os.environ['CH4_OA_PREFIX']).read_bytes()
    ref = json.loads(data)
    n = len(ref['actions'])
    if set(ref) != {'actions','pre'} or len(ref['pre']) != n+1:
        raise ValueError('prefix length')
    arm = os.environ['CH4_OA_ARM']
    log = (dst/'condition.jsonl').open('x',buffering=1)
    def emit(**r):
        log.write(json.dumps(r)+'\n')
    emit(arm=arm,release=n,sha256=hashlib.sha256(data).hexdigest())
    idx = -1
    original = HabitatMixin.act
    def check(p,observations,*args,**kwargs):
        nonlocal idx
        idx += 1
        if idx <= n:
            hashes = {k:hash_tensor(observations[k]) for k in ('rgb','depth','gps','compass')}
            if hashes != ref['pre'][idx]:
                emit(t=idx,mismatch=hashes)
                raise RuntimeError('condition input mismatch at '+str(idx))
        return original(p,observations,*args,**kwargs)
    def apply(p,action):
        if idx > n:
            return action
        if int(p._num_steps) != idx:
            raise RuntimeError('prefix time drift')
        if idx == n:
            emit(t=idx,released=True)
            return action
        a = int(action.item())
        b = ref['actions'][idx]
        emit(t=idx,suggestion=a,actual=b)
        if a==b:
            return action
        tilt = {4:1,5:-1}
        p._pitch_angle += (tilt.get(b,0)-tilt.get(a,0))*p._pitch_angle_offset
        if a==0:
            p._called_stop=False
        return torch.full_like(action,b)
    if arm=='axis90':
        import ch4_axis90_live
        ch4_axis90_live.install(dst,apply)
    else:
        (ch4_sector_live if arm=='G0' else ch4_oa_live).install(dst,apply)
    HabitatMixin.act=check

if __name__=='__main__':
    import sys
    write_prefix(sys.argv[1],sys.argv[2],int(sys.argv[3]))
