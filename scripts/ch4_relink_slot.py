"""Additional scheduling window for the same immutable single-run plan.

Only during the idle-2 runner's explicit yield to a running joint job
elsewhere. Both parents and every older active queue keep first refusal.
"""
import os
from pathlib import Path
import subprocess as sp
import time
import sys

POLICY='98de1d60f2524874fe5d8c06bfe3a4b3b830666c'
RUN='ch4_relink_landings_20270101a'
PRECEDING='ch4_relink_20270101a'
GPU=2


def eligible(free, util, own, age):
    return (15360<=free+own<15872 and 0<=util<=15 and 0<=age<=150 and
            free>=8960+max(0,6400-own))


def idle(a, slot):
    b=a.b
    read=a.read
    if slot and (slot.gpu!=GPU or time.time()-slot.start>360):
        return {}
    lanes=read(b.MAIN/'progress.json')['workers']
    if any(v.get('physical_gpu',v.get('gpu'))==GPU and v.get('stage')!='waiting_resources'
           for k,v in lanes.items() if k!='batch'):
        return {}
    main=lanes[str(GPU)]
    other=read(b.R/'ch4_p0_idle2_20270101a'/'progress.json')
    if other['stage']!='waiting_resources' or other.get('sample') or time.time()-other['time']>220:
        return {}
    joint=read(b.R/'ch4_joint28_20261231a'/'progress.json')
    if joint['stage']!='running' or joint['gpu'] not in (0,1,3) or joint.get('vision')==GPU:
        return {}
    for name in ['ch4_native14_20270101a','ch4_dock14_20270101a',
                 'ch4_negpairs_20261231a','ch4_p1pairs_20261231a']:
        job=read(b.R/name/'progress.json')
        if job['stage'] not in a.p.DONE and GPU in (job.get('gpu'),job.get('vision')):
            return {}
    mem=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines()
                 if x.startswith('MemAvailable:')))/2**20
    lim=b.LIMITS
    if (mem<lim['memory'] or os.getloadavg()[0]>lim['load'] or
            b.shutil.disk_usage(b.R).free/2**30<lim['disk'] or
            b.shutil.disk_usage('/dev/shm').free/2**30<lim['shm'] or
            not b.live.services.ready(14181,'gdino')):
        return {}
    def query(what):
        return sp.check_output(['nvidia-smi','-i',str(GPU),'--query-'+what,
                               '--format=csv,noheader,nounits'],text=True,timeout=12)
    own=0
    if slot:
        ports=read(slot.vision/'plan.json')['ports']
        groups={v['pid'] for v in ports.values() if v.get('gpu')==GPU}
        if len(groups)!=2 or set(ports)!={'sam','yolov7'}:
            return {}
        seen=set()
        for line in query('compute-apps=pid,used_memory').splitlines():
            pid,mb=map(int,line.split(','))
            try:
                group=pid if pid in groups else os.getpgid(pid)
            except ProcessLookupError:
                continue
            if group in groups:
                seen.add(group)
                own+=mb
        if seen!=groups:
            return {}
    free,util=map(int,query('gpu=memory.free,utilization.gpu').strip().split(','))
    return {GPU:(free,util)} if eligible(free,util,own,time.time()-main['t']) else {}


def main():
    sys.path.insert(0,str(Path.cwd()/'scripts'))
    import ch4_relink_single as a
    b=a.b
    dest=b.R/RUN
    sched=Path(__file__).resolve().parents[1]
    assert b.head(b.HERE)==POLICY and b.HERE==Path.cwd()
    assert not sp.check_output(['git','status','--porcelain'],cwd=sched)
    cfg=a.setup(POLICY)
    if dest.exists():
        assert cfg==a.read(dest/'plan.json')
    if sys.argv[1:]==['--check']:
        print('unchanged plan, spare sample',idle(a,None))
        return
    assert sys.argv[1:]==['--run']
    # Never overlap the original experiment or run when its result is unresolved.
    while True:
        state=a.read(b.R/PRECEDING/'progress.json')
        if state['stage']=='complete' and (b.R/PRECEDING/'result.json').is_file():
            break
        if state['stage'] in a.p.DONE:
            raise RuntimeError('previous job needs review')
        time.sleep(30)
    # Start a clean interpreter for normal plan validation and collection.
    os.execv(sys.executable,[sys.executable,'-Bu',str(Path(__file__).resolve()),'--resume'])


def resume():
    sys.path.insert(0,str(Path.cwd()/'scripts'))
    import ch4_relink_single as a
    b=a.b
    orig=a.available
    def sample(slot,windows):
        if slot and slot.gpu==GPU:
            return idle(a,slot)
        out=orig(slot,windows)
        out.pop(GPU,None)
        if not slot:
            out.update(idle(a,slot))
        return out
    a.available=sample
    prior=a.Lane.admit
    def admit(self,preferred):
        # Only the scheduler changes. The immutable plan and child stay identical.
        original=b.LIMITS
        b.LIMITS=dict(original,gpu_order=[*original['gpu_order'],GPU])
        try:
            return prior(self,preferred)
        finally:
            b.LIMITS=original
    a.Lane.admit=admit
    print('scheduler',b.head(Path(__file__).resolve().parents[1]),'idle2 15360:15872, warm 8960, util <=15, two nine-sample windows')
    sys.argv=[sys.argv[0],POLICY,str(b.R/RUN)]
    a.main()


if __name__=='__main__':
    (resume if sys.argv[1:]==['--resume'] else main)()
