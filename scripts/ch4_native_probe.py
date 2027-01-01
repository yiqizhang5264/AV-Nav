"""Single isolated native-confirmation docking probe. Read earlier queues only."""
from collections import deque
import os
import time

import ch4_dock14 as d
import ch4_revoke_probe as probe

b = d.b
HOOK = 'ch4_native_joint:install'
SOURCE = b.R / 'ch4_dock14_20270101a'
PLAN_SHA = 'ed10963d36d412067694a42c44e561e0395eba45b611e1ddbf6085c21bf969a2'
DONE = ('complete', 'needs_audit', 'interrupted', 'check_required')


def prepare(commit, uid):
    from ch4_native_audit import install_audit
    plan = SOURCE / 'plan.json'
    b.require(b.sha(plan) == PLAN_SHA, 'dock14 ledger changed')
    frozen = b.read(plan)
    rows = [r for r in frozen['rows'] if r['episode_uid'] == uid]
    b.require(len(rows) == 1 and b.read(b.live.check_spec(rows[0]))['initial_fork'] is None,
              'need exactly one from-birth episode')
    b.roster = lambda: [dict(rows[0], order='B')]
    b.HOOKS['B'] = d.neg.H['B'] = HOOK
    b.PORTS = range(36000, 36897, 3)
    b.LIMITS.update(gpu_order=[0, 3, 1], main_age=120, secondary_age=180,
                    load=75, memory=140, shm=60, cold=17920, warm=11520, vision_peak=6400,
                    sole_gpu3_cold=16896, mean_util=55, window=9, sample_seconds=5, max_warm_s=360)
    cfg = b.setup(commit)
    for key in ('seed', 'budget', 'env', 'supervisor', 'model', 'dataset', 'voxel',
                'side_unknown_fraction'):
        b.require(cfg[key] == frozen[key], 'runtime difference ' + key)
    for name, expected in frozen['sources'].items():
        b.require(b.sha(b.HERE / 'scripts' / name) == expected, 'frozen dependency changed: ' + name)
        cfg['sources'][name] = expected
    for name in ('ch4_native_joint.py', 'ch4_native_audit.py', 'ch4_native_probe.py',
                 'ch4_revoke_probe.py'):
        cfg['sources'][name] = b.sha(b.HERE / 'scripts' / name)
    cfg.update(hooks={'B': HOOK}, batch='isolated native confirmation joint docking',
               ordering='one unforced live reset', source=str(plan), source_sha256=PLAN_SHA,
               reference_commit=frozen['commit'], reference_arm='C',
               devices='one surplus GPU for policy, orientation and private vision, private CPU Qwen')
    install_audit(b, d.neg)
    return cfg


def spare(gpu, free, owned, stable, queues, dock_wait, recent):
    """Yield startup windows to earlier jobs, including the GPU 0 dock14 amendment."""
    lim = b.LIMITS
    total = free + owned
    # This window exists only with a single stable primary, no other
    # secondary task or reservation, and the full 6,400 MiB vision allowance.
    cold = lim['cold']
    if gpu == 3 and not any(gpu in row[1] and row[0] not in DONE for row in queues):
        cold = lim['sole_gpu3_cold']
    if (not stable or total < cold or
            free < cold - min(lim['vision_peak'], owned)):
        return False
    count = 0
    for stage, devices, allowed, threshold, preferred, age in queues:
        if stage in DONE:
            continue
        if gpu in devices:
            if stage != 'running' or age < lim['secondary_age']:
                return False
            count += 1
        elif not devices and gpu in allowed and preferred in (None, gpu) and total >= threshold:
            return False
    if count > 1:
        return False
    # dock14 starts below a 35% rolling mean. Leave a 5-point buffer for
    # sampling jitter, even when our private models temporarily hide capacity.
    dock_cold = 17920 if gpu == 0 else (22528 if count else 21504)
    if dock_wait and total >= dock_cold and len(recent) >= lim['window']:
        if sum(recent) / len(recent) < 40:
            return False
    return True


def census(slot=None, windows=None):
    lim = b.LIMITS
    if slot and time.time() - slot.start > lim['max_warm_s']:
        return {}
    # Reuse the frozen host, live service, primary-worker and GPU ownership checks.
    if slot:
        d.j.split.VISION = slot.gpu
    dock = b.read(SOURCE / 'progress.json')
    gpu = dock.get('gpu')
    waiting = dock['stage'] not in DONE and gpu is None
    extra = (dock['stage'], set() if gpu is None else {gpu}, (), 0, None, time.time() - dock['time'])
    main = b.read(b.MAIN / 'progress.json')
    lane = main.get('workers', {}).get('2', {})
    split = (b.read(b.R / d.PRIOR / 'progress.json')['stage'] == 'waiting_resources'
             and lane.get('stage') == 'waiting_resources' and time.time() - lane['t'] <= 180
             and 12288 <= lane.get('free_mib', 0) < 16384)
    eligible = {}
    def check(g, free, own, stable, queues):
        if split and g in (0, 3) and free + own >= 19456:
            return False
        eligible[g] = (g, free, own, stable, [*queues, extra], waiting)
        return True
    original = d.metrics.allow
    try:
        d.metrics.allow = check
        samples = d.census(slot)
    finally:
        d.metrics.allow = original
    allowed = {}
    for g in lim['gpu_order']:
        if g not in samples:
            if windows is not None:
                windows[g].clear()
            continue
        recent = windows[g] if windows is not None else []
        recent.append(samples[g][1])
        if spare(*eligible[g], recent):
            allowed[g] = samples[g]
    return allowed


class Lane(probe.Probe):
    def admit(self, preferred):
        windows = {g: deque(maxlen=b.LIMITS['window']) for g in b.LIMITS['gpu_order']}
        def sample(warm):
            return census(self.slot, windows)
        b.census = sample
        return super().admit(None)


if __name__ == '__main__':
    os.nice(max(0, 18 - os.nice(0)))
    probe.prepare = prepare
    probe.Probe = Lane
    b.census = lambda warm: census()
    probe.main()
