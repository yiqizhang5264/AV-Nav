"""One-factor diagnostic. Allow sparse missing side depth, never a detected near obstacle."""
from pathlib import Path
import json
import os
import time


def relaxed(dst):
    import ch4_reconcile
    import ch4_sector_live as live
    strict = live.check_shot
    def sparse(*args, **kwargs):
        check = strict(*args, **kwargs)
        sides = check['sides']
        ok = (all(s['near'] == 0 and s['unknown'] <= 0.005 * 32 * 480 for s in sides)
              and check['in_frame'] == 1 and check['supported'] >= .25
              and min(check['bands']) >= .2)
        assert ok or not check['valid']
        return dict(check, strict_before_framing=check['valid'], valid=bool(ok))
    live.check_shot = sparse
    ch4_reconcile.latest(dst)


def main():
    import argparse
    import ch4_live92 as batch
    p = argparse.ArgumentParser()
    p.add_argument('reference', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--gpu', type=int, required=True)
    a = p.parse_args()
    orig = batch.read(a.reference/'launch.json')
    result = batch.read(a.reference/'verified.json')
    assert orig['uid'] == result['uid'] and result['hook'] == 'ch4_reconcile:latest'
    batch.POLICY = Path(__file__).resolve().parents[1]
    dst = a.out.resolve()
    dst.mkdir(parents=True)
    slot = batch.Slot(dst, a.gpu)
    slot.chat, slot.vision = dst/'chat', dst/'vision'
    first = orig['first_call']
    last = first + result['qwen_calls'] - 1
    cmd = list(orig['cmd'])
    cmd[3] = str(dst/'run')
    for k, v in [('services',slot.chat), ('vision-services',slot.vision), ('gpu',a.gpu),
                 ('hook','ch4_side_depth_trial:relaxed')]:
        cmd[cmd.index('--'+k)+1] = str(v)
    ref = batch.read(Path(orig['chat'])/'plan.json')
    env = {k:v for k,v in slot.env.items() if k!='PYTORCH_CUDA_ALLOC_CONF'}
    qenv = dict(env,PYTHONPATH=str(batch.MIRROR), CUDA_VISIBLE_DEVICES='',
                OMP_NUM_THREADS='16', MKL_NUM_THREADS='16')
    batch.write(dst/'launch.json', dict(reference=str(a.reference), cmd=cmd,
            revision=batch.head(batch.POLICY), env=batch.ENV, source=orig, last_call=last))
    try:
        slot.procs[slot.chat] = batch.launch(['timeout','--kill-after=20','3600',ref['python'],'-Bu',
            'scripts/ch4_receipt_chat.py',slot.chat,ref['model'],orig['chat'],'--start',first,'--end',last],
            qenv,dst/'chat.log')
        slot.procs[slot.vision] = batch.launch([batch.PY,'-Bu',batch.HARNESS/'services.py',slot.vision,
            '--kind','vision','--base',batch.pair_port(),'--qgpu',0 if a.gpu else 2,
            '--vision-gpu',a.gpu,'--seconds',3600],env,dst/'vision.log')
        for _ in range(220):
            if any(s.poll() is not None for s in slot.procs.values()):
                raise RuntimeError('service startup failed')
            if all((f/'ready.json').exists() for f in slot.procs):
                break
            time.sleep(3)
        else:
            raise TimeoutError('services')
        plan = batch.read(slot.chat/'plan.json')
        assert plan['upstream_script'] == ref['script']
        assert all(plan[k]==ref[k] for k in ('model','python','dtype','backend','threads','packages'))
        print('starting', cmd, flush=True)
        rc = batch.launch(cmd,slot.env,dst/'launch.log').wait()
        if rc:
            raise RuntimeError('trial process failed '+str(rc))
        def trace(d):
            return [json.loads(r) for r in (d/'run/prefix.jsonl').read_text().splitlines()]
        old, new = trace(a.reference), trace(dst)
        def diff(k):
            return next((x['t'] for x,y in zip(old,new) if x[k]!=y[k]), None)
        batch.write(dst/'result.json',dict(old=result, first_sensor_diff=diff('pre'),
                 first_action_diff=diff('action'), shared_length=min(len(old),len(new)),
                 new=batch.read(dst/'run/executed.json')))
    finally:
        slot.stop()


if __name__ == '__main__':
    main()

