"""Schedule one frozen revoke probe on residual capacity, after prior queues."""
import os
import shutil
import subprocess
import time

import ch4_revoke_probe as probe

b = probe.batch
base_prepare = probe.prepare
base_admit = probe.Probe.admit


def prepare(commit, uid):
    cfg = base_prepare(commit, uid)
    b.LIMITS.update(gpu_order=[1, 0], main_lanes={'0':1,'1':2}, mean_util=65,
                    reserve_init=28672, main_age=120)
    cfg['sources']['ch4_spare_probe.py']=b.sha(b.HERE/'scripts/ch4_spare_probe.py')
    return cfg


def census(warm):
    lim = b.LIMITS
    free = lambda path: shutil.disk_usage(path).free / 2**30
    memory = next(int(s.split()[1]) for s in b.Path('/proc/meminfo').read_text().splitlines()
                  if s.startswith('MemAvailable:'))/2**20
    if (memory < lim['memory'] or free(b.R) < lim['disk'] or free('/dev/shm') < lim['shm']
            or os.getloadavg()[0]>lim['load'] or not b.live.services.ready(14181,'gdino')):
        return {}
    main, init, assoc = [b.read(d/'progress.json') for d in
                         (b.MAIN, b.INIT, b.R/'ch4_assoc20_20261229a')]
    info = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu',
                                    '--format=csv,noheader,nounits'],text=True,timeout=20)
    allowed = {}
    for s in info.splitlines():
        g,m,u = map(int,s.split(','))
        if g not in lim['gpu_order'] or m < lim['warm' if warm else 'cold']:
            continue
        if g in (assoc.get('gpu'),init.get('gpu')):
            continue
        if g==0:
            # Do not compete for a window usable by the earlier queues.
            if (assoc['stage'] not in ('running','complete','needs_audit','interrupted')
                    and assoc.get('preferred') not in (2,3)):
                continue
            if init['stage']=='waiting_resources':
                # During service startup add back the private vision footprint.
                own = 0
                if warm:
                    work = next(iter(sorted((probe_root/'services').glob(f'gpu{g}_*'),reverse=True)),None)
                    if not work or not (work/'vision/ready.json').is_file():
                        continue
                    ports = b.read(work/'vision/plan.json')['ports']
                    pids = {v['pid'] for v in ports.values() if v.get('gpu')==g and 'pid' in v}
                    proc = subprocess.check_output(['nvidia-smi','-i',str(g),
                        '--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],
                        text=True,timeout=15)
                    mem = dict(tuple(map(int,line.split(','))) for line in proc.splitlines())
                    # services.py starts each model via a private timeout
                    # process group. The CUDA PID belongs to its child.
                    seen = set()
                    for pid,amount in mem.items():
                        try:
                            group = pid if pid in pids else os.getpgid(pid)
                        except ProcessLookupError:
                            continue
                        if group in pids:
                            seen.add(group)
                            own += amount
                    if len(pids)!=2 or seen!=pids:
                        continue
                if m + own >= lim['reserve_init']:
                    continue
            elif init['stage'] not in ('running','complete','needs_audit','interrupted'):
                continue
        lanes = [v for k,v in main['workers'].items() if k!='batch' and
                 v.get('physical_gpu',v.get('gpu'))==g]
        if not main.get('complete') and main['stage']!='complete':
            if len(lanes)!=lim['main_lanes'][str(g)] or any(
                    v['stage']!='running' or time.time()-v['t'] < lim['main_age'] for v in lanes):
                continue
        allowed[g] = m,u
    return allowed


def spare(self,preferred):
    return base_admit(self,None)


if __name__=='__main__':
    import sys
    probe_root=b.Path(sys.argv[1]).resolve()
    probe.prepare=prepare
    b.census=census
    probe.Probe.admit=spare
    probe.main()
