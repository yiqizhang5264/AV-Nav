"""Run the joint-stance probe on spare capacity with separate vision and policy devices."""
import os
import sys
import time
from pathlib import Path

import ch4_joint_probe as joint
import ch4_binding_probe as split

b, probe = joint.b, joint.probe
V, P = split.VISION, split.POLICY


def prepare(commit, uid):
    cfg = joint.prepare(commit, uid)
    cfg['devices'] = dict(policy=P, orientation=P, vision=V, qwen='cpu')
    b.LIMITS.update(gpu_order=[V,P], main_lanes={'0':1,'2':1}, cold=19456,
                    warm=12288, vision_peak=6400, policy_free=12288,
                    policy_queue_threshold=16384, reserve_assoc=22528,
                    mean_util={'0':70, '2':55}, sample_seconds=5, window=9)
    for f in ['ch4_binding_probe.py', 'ch4_joint_split.py']:
        cfg['sources'][f] = b.sha(b.HERE/'scripts'/f)
    return cfg


def census(slot=None):
    lim = b.LIMITS
    main = b.read(b.MAIN/'progress.json')
    other = [b.read(b.R/key/'progress.json') for key in ('ch4_init30_20261228a',
             'ch4_assoc20_20261229a','ch4_negpairs_20261231a','ch4_p1pairs_20261231a')]
    if any(s.get('gpu') in (V,P) for s in other):
        return {}
    vision,policy = (main['workers'][str(g)] for g in (V,P))
    if (vision['stage']!='running' or time.time()-vision['t']<lim['main_age']
            or policy['stage']!='waiting_resources' or time.time()-policy['t']>180):
        return {}
    mem = next(int(x.split()[1]) for x in Path('/proc/meminfo').read_text().splitlines()
               if x.startswith('MemAvailable:'))/2**20
    if (mem<lim['memory'] or b.shutil.disk_usage(b.R).free/2**30<lim['disk']
            or b.shutil.disk_usage('/dev/shm').free/2**30<lim['shm']
            or os.getloadavg()[0]>lim['load'] or not b.live.services.ready(14181,'gdino')):
        return {}
    own = split.vision_usage(slot) if slot else 0
    snap = {}
    data = b.sp.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu',
                               '--format=csv,noheader,nounits'],text=True,timeout=15)
    for line in data.splitlines():
        g,m,u = map(int,line.split(','))
        if g in (V,P):
            snap[g] = dict(free=m,util=u,private=own if g==V else 0)
    vf,pf = snap[V]['free'],snap[P]['free']
    if not lim['policy_free']<=pf<lim['policy_queue_threshold']:
        return {}  # first refusal to the main queue
    if vf+own<lim['cold'] or vf<lim['warm']+max(0,lim['vision_peak']-own):
        return {}
    # assoc20 explicitly yields 0 while init30 runs on 3. P1 itself yields
    # assoc20's preferred device. Only guard a larger window when the queue
    # can actually enter, otherwise ordinary memory fluctuations break startup.
    init, assoc, _, p1 = other
    held = (init['stage']=='running' and init.get('gpu')==3
            and assoc['stage']=='waiting_resources' and assoc.get('preferred')==V)
    if not held and vf+own>=lim['reserve_assoc']:
        return {}
    return snap


if __name__=='__main__':
    os.nice(max(0,15-os.nice(0)))
    joint.spare.probe_root=Path(sys.argv[1]).resolve()
    probe.prepare=prepare
    probe.Probe=split.BindingProbe
    b.census=split.census=census
    probe.main()
