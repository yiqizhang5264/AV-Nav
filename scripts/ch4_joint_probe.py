"""One from-birth evaluation in spare capacity; keep every current queue intact."""
import os
import sys
from pathlib import Path

import ch4_early_probe as early
import ch4_neg_batch as neg

b, probe, spare = early.batch, early.probe, early.parent.spare
HOOK = 'ch4_joint_live:install'
FROZEN = b.R/'ch4_negpairs_20261231a'


def prepare(commit, uid):
    src = b.read(FROZEN/'plan.json')
    matches = [r for r in src['rows'] if r['episode_uid']==uid]
    b.require(len(matches)==1, 'missing or ambiguous frozen case')
    row = matches[0]
    pair = b.read(FROZEN/'pairs.json')[uid]
    reference = Path(pair['path_B'])
    b.require(b.read(reference/'identity.json')['episode_sha256']==row['canonical_sha256']
              and b.read(reference/'birth.json')['control']=='live_from_reset','invalid reference')
    b.roster = lambda: [row]
    cfg = early.prepare(commit, uid)
    b.require(all(cfg[x]==src[x] for x in ('seed','budget','env','supervisor','model','dataset','voxel',
                                          'side_unknown_fraction')), 'different policy conditions')
    b.HOOKS['B'] = cfg['hooks']['B'] = neg.H['B'] = HOOK
    b.live.collect = neg.collect
    b.LIMITS.update(gpu_order=[0], main_lanes={'0':1}, cold=24576, warm=18432, mean_util=55, window=9)
    b.PORTS = range(13002,13998,3)
    for name in ('ch4_joint_stance','ch4_joint_live','ch4_joint_probe','ch4_revoke_live',
                 'ch4_spare_probe','ch4_neg_batch'):
        cfg['sources'][name+'.py']=b.sha(b.HERE/'scripts'/(name+'.py'))
    cfg.update(port_range=[b.PORTS.start,b.PORTS.stop], devices=dict(policy=0,orientation=0,vision=0,qwen='cpu'),
               source=str(FROZEN), batch='single P0 + joint docking', control_run=str(reference),
               reference_commit=src['commit'])
    return cfg


def census(warm):
    def progress(name):
        return b.read(b.R/name/'progress.json')
    init, assoc, p0, p1 = map(progress, ('ch4_init30_20261228a', 'ch4_assoc20_20261229a',
                                        'ch4_negpairs_20261231a','ch4_p1pairs_20261231a'))
    if any(x.get('gpu')==0 for x in (init,assoc,p0,p1)):
        return {}
    # assoc20 cannot enter GPU 0 while init30 runs on 3. P1 reserves the
    # preferred device of assoc20 during the wait. Use only that idle window.
    if (init['stage']!='running' or init.get('gpu')!=3 or assoc['stage']!='waiting_resources'
            or assoc.get('preferred')!=0 or p1.get('gpu')==0):
        return {}
    # The standard spare.census guard for the priority queues assumes no other
    # queue reservations. Check actual eligibility above and retain load checks.
    lim = b.LIMITS
    memory = next(int(x.split()[1]) for x in Path('/proc/meminfo').read_text().splitlines()
                  if x.startswith('MemAvailable:')) / 2**20
    if (memory < lim['memory'] or b.shutil.disk_usage(b.R).free/2**30 < lim['disk']
            or b.shutil.disk_usage('/dev/shm').free/2**30 < lim['shm']
            or os.getloadavg()[0]>lim['load'] or not b.live.services.ready(14181,'gdino')):
        return {}
    main = b.read(b.MAIN/'progress.json')
    lanes = [x for k,x in main['workers'].items() if k!='batch' and x.get('physical_gpu',x.get('gpu'))==0]
    if len(lanes)!=1 or lanes[0]['stage']!='running' or b.time.time()-lanes[0]['t'] < lim['main_age']:
        return {}
    raw = b.sp.check_output(['nvidia-smi','-i','0','--query-gpu=memory.free,utilization.gpu',
                             '--format=csv,noheader,nounits'],text=True,timeout=15)
    mem, util = map(int,raw.strip().split(','))
    return {0:(mem,util)} if mem>=lim['warm' if warm else 'cold'] else {}


if __name__=='__main__':
    os.nice(max(0,15-os.nice(0)))
    spare.probe_root=Path(sys.argv[1]).resolve()
    probe.prepare=prepare
    b.census=census
    probe.Probe.admit=spare.spare
    probe.main()
