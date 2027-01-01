"""Admit only when existing HM3D and paired jobs have priority."""
import os
from pathlib import Path
import subprocess as sp
import time
import sys


def idle_gap(cards,p1):
    # The joint queue reserves 2 for its policy if 0 or 3 can host vision.
    # When P1 occupies the sole such card, it cannot do so. The idle-2
    # P0 scheduler still defers because its screen uses only free memory.
    g=p1.get('gpu')
    return (p1.get('stage')=='running' and g in (0,3)
            and cards[g][0]>=19456 and cards[3-g][0]<19456)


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
    if main['stage']!='waiting_resources' or read(b.MAIN/'queue.json')['limits']['cold_mib']<15872:
        return {}
    if joint.get('gpu')==GPU or joint.get('vision')==GPU:
        return {}
    waiting=joint['stage']=='waiting_resources'
    if waiting:
        if joint.get('gpu') is not None or joint.get('vision') is not None or joint.get('sample') or time.time()-joint['time']>180:
            return {}
    elif joint['stage']!='running' or joint.get('gpu') not in (0,1,3):
        return {}
    for name in ['ch4_assoc20_20261229a','ch4_init30_20261228a','ch4_native14_20270101a','ch4_dock14_20270101a',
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
    sample=sp.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu',
                '--format=csv,noheader,nounits'],text=True,timeout=12)
    cards={i:(m,u) for i,m,u in (map(int,s.split(',')) for s in sample.splitlines())}
    if waiting and not idle_gap(cards,read(b.R/'ch4_p1pairs_20261231a'/'progress.json')):
        return {}
    free,util=cards[GPU]
    return {GPU:(free,util)} if eligible(free,util,own,time.time()-main['t']) else {}



def configure():
    import ch4_relink_single as a
    a.HOOK='ch4_floorproof:install'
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

    return a


def main():
    configure().main()


if __name__=='__main__':
    main()
