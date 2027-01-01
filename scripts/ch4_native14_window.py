"""Scheduling only. Same pinned worker and queue, accept transient VRAM dips on GPU 3.
Keep original start and pre-launch headroom AND require the original threshold on
average. No exceptions to host, primary, queue reservation or utilization checks.
"""
from collections import deque
from pathlib import Path
import os
import sys
import time
import subprocess as sp

POLICY='dbc965beb5b18403180a5dec22157a99f9361a59'
PLAN='e013a07be1faecf72248b34c5effb0738446853af56fa2f26aa6701a016b2132'
SAMPLE_FLOOR=15872
ADMIT=16896
VISION=6400


def ready(window, size, limit):
    return (len(window)==size and window[-1][0]>=ADMIT
            and min(x for x,u in window)>=SAMPLE_FLOOR
            and sum(x for x,u in window)>=ADMIT*size
            and sum(u for x,u in window)<limit*size)


def main():
    sys.path.insert(0,str(Path.cwd()/'scripts'))
    import ch4_native14 as q
    b,p=q.b,q.probe
    root=b.R/'ch4_native14_20270101a'
    scheduler=Path(__file__).resolve().parents[1]
    check=b.require
    check(Path.cwd()==b.HERE and b.head(b.HERE)==POLICY and b.sha(root/'plan.json')==PLAN,
          'worker or frozen plan changed')
    check(not sp.check_output(['git','status','--porcelain'],cwd=scheduler),'dirty adapter')
    meta=dict(scheduler=b.head(scheduler),sample_floor=SAMPLE_FLOOR,
              simultaneous_mean_and_latest=ADMIT,vision_allowance=VISION,plan_hash=PLAN)
    print(time.ctime(),meta,flush=True)
    if sys.argv[1:]==['--check']:
        check(q.setup(POLICY)==q.read(root/'plan.json'),'plan changed')
        print('same configuration',p.census())
        return
    check(len(sys.argv)==1,'unexpected arguments')
    original=p.spare
    pub=q.Runner.publish
    def publish(self,stage,**fields):
        return pub(self,stage,scheduling=meta,**fields)
    q.Runner.publish=publish

    def admit(self, preferred):
        lim=b.LIMITS
        size=lim['window']
        def clean():
            return {g:deque(maxlen=size) for g in lim['gpu_order']}
        samples,loads=clean(),clean()
        last=0.
        allowed={}
        def spare(g,free,own,stable,queues,dock_wait,recent):
            single=(g==3 and not any(3 in e[1] and e[0] not in p.DONE for e in queues))
            # The same memory, CPU, utilization and queue checks apply regardless of
            # warm-up. Only the sample retention gate can differ for a sole primary.
            if single:
                assert lim['sole_gpu3_cold']==ADMIT and lim['vision_peak']==VISION
                lim['sole_gpu3_cold']=SAMPLE_FLOOR
            try:
                ok=original(g,free,own,stable,queues,dock_wait,recent)
            finally:
                if single:lim['sole_gpu3_cold']=ADMIT
            if ok:
                allowed[g]=(free+min(own,VISION),single)
            return ok

        p.spare=spare
        try:
            while True:
                allowed.clear()
                if self.slot and any(proc.poll() is not None for proc in self.slot.procs.values()):
                    self.release()
                    samples,loads=clean(),clean()
                try:
                    snap=p.census(self.slot,loads)
                except (OSError,ValueError,sp.SubprocessError) as exc:
                    print('sample failed',repr(exc),flush=True)
                    snap={}
                if self.slot and self.slot.gpu not in snap:
                    self.release()
                    samples,loads=clean(),clean()
                    time.sleep(20)
                    continue
                for g,win in samples.items():
                    if g not in snap:
                        win.clear()
                        continue
                    avail,single=allowed[g]
                    win.append((avail,snap[g][1]))
                    if not ready(win,size,lim['mean_util']):continue
                    if not single and min(x for x,u in win)<lim['cold']:continue
                    if self.slot:
                        self.status('admitted',window=list(win),sample=snap)
                        return
                    self.slot=b.Private(self.root,g)
                    self.slot.env['CH4_OA_GPU']=str(g)
                    self.status('private_services',window=list(win),sample=snap)
                    try:
                        self.slot.ready()
                    except (ValueError,TimeoutError,OSError,RuntimeError) as exc:
                        self.status('service_retry',error=repr(exc))
                        self.release()
                        time.sleep(80)
                    samples,loads=clean(),clean()
                    break
                if time.time()-last>150:
                    self.status('waiting_resources',sample=snap)
                    last=time.time()
                time.sleep(lim['sample_seconds'])
        finally:
            p.spare=original
    q.Runner.admit=admit
    sys.argv=[sys.argv[0],POLICY,str(root)]
    q.main()


if __name__=='__main__':
    main()
