"""Scheduling adapter only. Import the deployed policies from a pinned, separate worktree."""
from collections import deque
from pathlib import Path
import os
import signal
import subprocess as sp
import sys
import time

POLICY = '193a5b8ab61187a089bcc0dd865d049fca9ea672'
PLAN = '787a2b52e14aaaa39a45d070a5e8c8d43061d15a25240ebcbe31c64a0c666d42'
# MiB budgets. Keep a separate allowance for every main lane's next admission.
POLICY_PEAK, VISION_PEAK = 5120, 6400
COLD_0, SPLIT_0, SPLIT_V = 15360, 12288, 14336
IDLE_CEILING = {0:16384, 2:15872}
ROUTES = [(0,0),(0,1),(0,3),(2,2),(3,3),(1,1)]
WINDOW, MEAN, INTERVAL = 9, 20, 5


def permits(g, charge, free, owned, lanes, incumbent, completed=False):
    """Return the block reason, or None. Credits only apply to the next main start."""
    if incumbent:
        return 'existing worker or startup'
    effective = free + min(owned, VISION_PEAK)
    same = charge == POLICY_PEAK + VISION_PEAK
    floor = ((COLD_0 if g in (0,2) else 16384) if same else
             SPLIT_0 if charge == POLICY_PEAK else SPLIT_V)
    if effective < floor:
        return 'free memory below %d' % floor
    if completed:
        return None
    if (g in IDLE_CEILING and same and len(lanes)==1 and lanes[0][0]=='idle'
            and effective < IDLE_CEILING[g]):
        return None
    if len(lanes)!=(2 if g==1 else 1) or any(stage!='running' for stage,_,_ in lanes):
        return 'main not established'
    # No credit for other processes or services. Each main launcher can
    # reclaim only its own child when that child's episode finishes.
    for _,required,child in lanes:
        if effective - charge + min(child, POLICY_PEAK) < required + 256:
            return 'reserve next main episode'
    return None


def worker_use(g, lanes):
    usage = {}
    if not lanes:
        return usage
    raw = sp.check_output(['nvidia-smi','-i',str(g),'--query-compute-apps=pid,used_memory',
                           '--format=csv,noheader,nounits'],text=True,timeout=8)
    for line in raw.splitlines():
        pid, mib = map(int,line.split(','))
        proc=Path('/proc')/str(pid)
        try:
            parent=int((proc/'stat').read_text().split(') ')[-1].split()[1])
            if parent not in lanes or proc.stat().st_uid!=os.getuid():
                continue
            run=lanes[parent]
            if (proc/'cwd').resolve()==(run/'workspace').resolve():
                usage[parent]=mib
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    return usage


def lane_state(main,g):
    now=time.time()
    result=[]
    lanes={}
    for key,item in main['workers'].items():
        if key=='batch' or item.get('physical_gpu',item.get('gpu'))!=g:
            continue
        if item['stage']=='waiting_resources' and 0<=now-item['t']<=150:
            result.append(('idle',0,0))
        elif room.prior.advancing(item,room.b.LIMITS,False):
            path=Path(item['run'])
            pid=room.read(path.parent/'pid.json')['pid']
            lanes[pid]=path
            # GPU 1b uses the more conservative degraded restart threshold.
            result.append(('running',16384 if key=='1b' else 10240,pid))
        else:
            result.append(('stale',0,0))
    usage=worker_use(g,lanes)
    return [(stage,required,usage.get(pid,0)) for stage,required,pid in result]


def census(slot):
    b=room.b
    lim=b.LIMITS
    if slot and (time.time()-slot.start>lim['max_warm_s'] or
                 any(p.poll() is not None for p in slot.procs.values())):
        return {},dict(wait='expired or exited private service')
    host=dict(memory=int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines()
                               if s.startswith('MemAvailable:')))/2**20,
              disk=b.shutil.disk_usage(b.R).free/2**30,
              shm=b.shutil.disk_usage('/dev/shm').free/2**30,load=os.getloadavg()[0])
    if any(host[k]<lim[k] for k in ('memory','disk','shm')) or host['load']>lim['load']:
        return {},dict(wait='host resources',host=host)
    if not b.live.services.ready(14181,'gdino'):
        return {},dict(wait='pinned GDINO unavailable')
    main=room.read(b.MAIN/'progress.json')
    complete=main.get('complete') or main['stage']=='complete'
    routes=[(slot.gpu,slot.vision_gpu)] if slot else ROUTES
    own=0
    if slot:
        room.prior.split.VISION=slot.vision_gpu
        own=room.prior.split.vision_usage(slot)
    gs=set(q for k in routes for q in k)
    data=sp.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu',
                    '--format=csv,noheader,nounits'],text=True,timeout=10)
    snap={g:(m,u) for g,m,u in (map(int,s.split(','))for s in data.splitlines())}
    credit={g:own if slot and slot.vision_gpu==g else 0 for g in gs}
    lanes={g:lane_state(main,g) if not complete and snap[g][0]+credit[g]>=SPLIT_0 else [] for g in gs}
    queues={k:room.read(b.R/k/'progress.json') for k in (*room.prior.RUNS,room.SOURCE.name)}
    # This batch may precede waiting queues, but never overlaps an assigned
    # auxiliary, a warmup, or a worker in progress on either chosen device.
    busy={q.get(k) for q in queues.values() if q['stage'] not in room.prior.DONE
          for k in ('gpu','vision')}
    allowed,blocked={},{}
    for p,v in routes:
        reasons={}
        for g in {p,v}:
            cost=(POLICY_PEAK if g==p else 0)+(VISION_PEAK if g==v else 0)
            m,u=snap[g]
            why=permits(g,cost,m,credit[g],lanes[g],g in busy,complete)
            if why or not 0<=u<=100:
                reasons[g]=why or 'no utilization'
        if reasons:
            blocked[str((p,v))]=reasons
        else:
            allowed[(p,v)]=[snap[p][1],snap[v][1]]
    return allowed,dict(host=host,sample=snap,private_mib=own,blocked=blocked,main_lanes=lanes)


def qualified(window):
    return len(window)==WINDOW and all(sum(q)<=len(q)*MEAN and q[-1]<=MEAN for q in zip(*window))


def classes():
    class Slot(room.Slot):
        def ready(self):
            # Only the private service launcher sees the vision GPU.
            policy=self.gpu
            try:
                self.gpu=self.vision_gpu
                self.env['CUDA_VISIBLE_DEVICES']=str(self.vision_gpu)
                super().ready()
            finally:
                self.gpu=policy
                self.env.update(CUDA_VISIBLE_DEVICES=str(policy),CH4_OA_GPU=str(policy))
                self.env.pop('PYTORCH_NO_CUDA_MEMORY_CACHING',None)

    class Lane(room.Lane):
        def status(self,stage,**kw):
            super().status(stage,vision=self.slot.vision_gpu if self.slot else None,
                           scheduling_revision=revision,**kw)

        def admit(self,arm):
            history={k:deque(maxlen=WINDOW) for k in ROUTES}
            last=0
            while True:
                try:
                    allowed,info=census(self.slot)
                except (OSError,ValueError,KeyError,sp.SubprocessError) as err:
                    allowed,info={},dict(wait=repr(err))
                for k,window in history.items():
                    if k in allowed:
                        window.append(allowed[k])
                    else:
                        window.clear()
                if self.slot and not allowed:
                    self.release()
                    self.status('waiting_resources',released=True,**info)
                    time.sleep(25)
                    continue
                route=next((k for k in ROUTES if qualified(history[k])),None)
                if route:
                    # Resample the owned memory and queue reservations immediately
                    # before any service load and once more before each fresh reset.
                    try:
                        final,check_info=census(self.slot)
                    except (OSError,ValueError,KeyError,sp.SubprocessError):
                        final={}
                    if route not in final or max(final[route])>MEAN:
                        history[route].clear()
                        time.sleep(INTERVAL)
                        continue
                    if self.slot:
                        self.status('admitted',window=list(history[route]),**check_info)
                        return
                    p,v=route
                    self.slot=Slot(self.root,p,arm,True)
                    self.slot.vision_gpu=v
                    self.status('private_services',window=list(history[route]),**check_info)
                    try:
                        self.slot.ready()
                    except (RuntimeError,ValueError,TimeoutError,OSError,sp.SubprocessError) as err:
                        self.status('service_retry',error=repr(err))
                        self.release()
                        time.sleep(90)
                    for window in history.values():
                        window.clear()
                    continue
                if time.time()-last>=25:
                    self.status('waiting_resources',limit=MEAN,
                              utilization={str(k):list(w)for k,w in history.items() if w},**info)
                    last=time.time()
                time.sleep(INTERVAL if allowed else 10)
    return Lane

def replace_waiter(lane,meta,lock):
    import fcntl
    root=room.DEST
    b=room.b
    prior=room.read(root/'start.json')
    old=prior['pid']
    proc=Path('/proc')/str(old)
    expect=[sys.executable,'-Bu',*prior['argv']]
    def unchanged():
        q=room.read(root/'progress.json')
        b.require(proc.stat().st_uid==os.getuid() and (proc/'cwd').resolve()==b.HERE
              and (proc/'cmdline').read_bytes().decode().strip(chr(0)).split(chr(0))==expect
              and prior['argv']==['scripts/ch4_room4.py',POLICY,str(root),'--no-vision-cache']
              and q['pid']==old and q['commit']==POLICY and q['stage']=='waiting_resources'
              and q['gpu'] is None and not q['accepted'] and q['current']['arm']=='A'
              and not any((root/n).exists() for n in ('episodes','services','complete.json','results.json'))
              and not any(f.read_text().strip() for f in (proc/'task').glob('*/children')),
              'not a pristine idle four-arm dispatcher')
        return q
    previous=unchanged()
    b.require((proc/'wchan').read_text().strip() in ('do_select','hrtimer_nanosleep','__x64_sys_select',
                'do_sys_poll','schedule_hrtimeout_range_clock'), 'retry while dispatcher sleeps')
    b.require(not (root/'priority_dispatch.json').exists(),'already switched')
    os.kill(old,signal.SIGSTOP)
    try:
        for _ in range(40):
            if (proc/'stat').read_text().split(') ')[-1].startswith('T '):
                break
            time.sleep(.025)
        else:
            raise RuntimeError('could not verify stopped idle dispatcher')
        previous=unchanged()
        b.write(root/'priority_dispatch.json',dict(meta,prior=previous,old_pid=old,new_pid=os.getpid()))
        # Hand off the progress heartbeat to the already validated replacement.
        lane.active=previous['current']
        lane.status('waiting_resources',handoff=True)
        os.kill(old,signal.SIGTERM)
    finally:
        try:
            os.kill(old,signal.SIGCONT)
        except ProcessLookupError:
            pass
    fcntl.flock(lock,fcntl.LOCK_EX)


def main():
    global room, revision
    os.nice(max(0,19-os.nice(0)))
    src=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(Path.cwd()/'scripts'))
    import ch4_room4 as room
    b=room.b
    revision=b.head(src)
    b.require(Path.cwd()==b.HERE and src!=b.HERE and b.head(b.HERE)==POLICY
              and not sp.check_output(['git','status','--porcelain'],cwd=src)
              and b.sha(room.DEST/'plan.json')==PLAN,'workspace changed')
    cfg=room.setup(POLICY,True)
    b.require(cfg==room.read(room.DEST/'plan.json'),'updated policy configuration')
    mode,expected=sys.argv[1:]
    b.require(expected==revision and mode in ('--check','--adopt'),'controller revision or mode')
    meta=dict(time=time.time(),controller=revision,policy=POLICY,plan_sha256=PLAN,
              window=WINDOW,mean_util=MEAN,sample_seconds=INTERVAL,order=ROUTES,
              cold_0=COLD_0,policy_only=SPLIT_0,vision_only=SPLIT_V,
              next_main_guard=256,vision_peak=VISION_PEAK,policy_peak=POLICY_PEAK,
              selection='waiting four-arm priority after in-flight jobs, stable before and after warmup')
    print(time.ctime(),meta,census(None),flush=True)
    if mode=='--check':
        return
    lane=classes()(room.DEST,cfg)
    with (room.DEST/'lock').open('a') as lock:
        replace_waiter(lane,meta,lock)
        lane.execute()


if __name__=='__main__':
    main()
