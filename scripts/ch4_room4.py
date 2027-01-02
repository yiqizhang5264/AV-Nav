"""Four serial, fresh Habitat resets on one archived case. No replay or retry."""
import argparse
from collections import deque
import fcntl
import os
from pathlib import Path
import shutil
import socket
import subprocess as sp
import sys
import time
import traceback

import ch4_opportunity34 as prior

b, read, check = prior.b, prior.read, prior.check
UID = '4ok3usBNeis:61'
ARMS = 'ABCD'
FACTORS = {arm: dict(room=arm in 'BD', hold=arm in 'CD', sa_seed=100) for arm in ARMS}
HOOK = 'ch4_room4_live:install'
SOURCE = b.R / 'ch4_opportunity34_20270102d'
PLAN_SHA = '24fba3a0601313ebeee7af324001eedc136421c63d3224cbfa94e60b28b7416f'
DEST = b.R / 'ch4_room4_20270102a'
SCRIPTS = ('ch4_room4.py', 'ch4_room4_core.py', 'ch4_room4_live.py', 'ch4_local_chat.py')
PORTS = {arm: range(41001 + 600*i, 41601 + 600*i, 3) for i, arm in enumerate(ARMS)}


def setup(commit, no_cache):
    check(b.sha(SOURCE/'plan.json') == PLAN_SHA, 'changed opportunity34 plan')
    frozen = read(SOURCE/'plan.json')
    row, = [r for r in frozen['rows'] if r['episode_uid'] == UID]
    base = frozen['hooks'][row['old_version'][:7]]['B']
    check(base == 'ch4_opportunity_live:install_name' and int(row['global_index']) == 378, 'case')
    b.live.check_spec(row)
    b.roster = lambda: [dict(row, order=ARMS)]
    b.HOOKS = dict.fromkeys(ARMS, HOOK)
    b.PORTS = range(PORTS['A'].start, PORTS['D'].stop, 3)
    b.LIMITS.update(frozen['limits'])
    lim = b.LIMITS
    lim.update(mean_util=20, sample_seconds=5, policy_budget=5120, reserve=4864 if no_cache else 6400,
               opportunity_cold=frozen['limits']['cold'])
    lim['warm'] = lim['policy_budget'] + lim['reserve']
    lim['cold'] = lim['warm'] + lim['vision_peak']
    cfg = b.setup(commit)
    for key in ('seed', 'budget', 'env', 'supervisor', 'model', 'dataset', 'voxel',
                'side_unknown_fraction', 'python', 'policy_parent'):
        check(cfg[key] == frozen[key], 'runtime drift ' + key)
    for name, digest in frozen['sources'].items():
        check(b.sha(b.HERE/'scripts'/name) == digest, 'opportunity34 dependency changed ' + name)
    cfg['sources'].update(frozen['sources'])
    cfg['sources'].update({f: b.sha(b.HERE/'scripts'/f) for f in SCRIPTS})
    cfg.update(source=str(SOURCE/'plan.json'), source_sha256=PLAN_SHA, source_commit=frozen['commit'],
               base_hook=base, ordering=ARMS, factors=FACTORS,
               batch='one diagnostic case, four independent natural terminals',
               devices='one low priority GPU, private CPU Qwen, private YOLO and SAM per arm',
               private_vision_no_cache=no_cache, ports={k: [v.start, v.stop] for k, v in PORTS.items()})
    # All four variants use the name-based opportunity B audit, including A.
    prior.SOURCES_USED = cfg['sources']
    prior.hooks = lambda _: {'B': HOOK}
    b.live.collect = collect
    b.live.HOOK = HOOK
    return cfg


def collect(run, row, commit, chat, first, *, expected_hook):
    attempt = run.parent
    arm = attempt.parent.name
    trace = attempt/'room.jsonl'
    check(arm in PORTS and expected_hook == HOOK and first == 1, 'arm, hook or reused chat')
    result = prior.collect(run, row, commit, chat, first, expected_hook=HOOK)
    records = b.lines(trace)
    check(records and all(e['arm'] == arm for e in records) and records[0]['event'] == 'install'
          and all(records[0][k] == v for k, v in FACTORS[arm].items())
          and all(e['event'] != 'install' for e in records[1:]), 'missing or mixed room trace')
    launch = read(attempt/'launch.json')
    check(launch['commit'] == commit and launch['uid'] == UID and launch['chat'] == str(chat),
          'worker launch mismatch')
    settings = read(run/'single_env.json')
    check(settings['service_snapshots'] == {str(p): b.sha(p/'plan.json')
          for p in (chat, Path(launch['vision']))}, 'private service mismatch')
    port = int(settings['qwen_port'])
    ports = read(run/'launch.json')['ports']
    check(port in PORTS[arm] and int(ports['YOLOV7_PORT']) == port+1 and int(ports['SAM_PORT']) == port+2
          and ports['OPENAI_BASE_URL'] == f'http://127.0.0.1:{port}/v1', 'wrong private endpoints')
    result.update(arm=arm, room_trace=str(trace), room_sha256=b.sha(trace), room_records=len(records),
                  initial_observation=b.lines(run/'prefix.jsonl')[0]['pre'])
    return result


class Slot(b.Private):
    def __init__(self, root, gpu, arm, no_cache):
        super().__init__(root, gpu)
        self.arm = arm
        # The upstream helper checks both vision ports. Also check our CPU
        # server's base port, which other queues might have acquired dynamically.
        for _ in range(20):
            self.base = b.live.pair_port(PORTS[arm])
            try:
                with socket.socket() as sock:
                    sock.bind(('127.0.0.1', self.base))
                break
            except OSError:
                continue
        else:
            raise RuntimeError('no private loopback ports')
        self.env.update(CH4_OA_GPU=str(gpu), CH4_LOOPBACK_PORT=str(self.base))
        self.env.pop('PYTORCH_NO_CUDA_MEMORY_CACHING', None)
        if no_cache:
            self.env['PYTORCH_NO_CUDA_MEMORY_CACHING'] = '1'

    def vision_base(self):
        return self.base

    def attempt(self, row, dst):
        self.env.pop('PYTORCH_NO_CUDA_MEMORY_CACHING', None)
        self.env.update(CH4_ROOM4_ARM=self.arm, CH4_ROOM4_TRACE=str(dst/'room.jsonl'))
        check(b.live.HOOK == HOOK and dst.parent.name == self.arm, 'wrong hook or arm')
        keys = (*b.live.ENV, 'CH4_ROOM4_ARM', 'CH4_ROOM4_TRACE', 'CH4_LOOPBACK_PORT', 'CUDA_VISIBLE_DEVICES')
        b.write(dst/'environment.json', {k: self.env[k] for k in keys})
        return super().attempt(row, dst)


def opportunity_wants(g, main, jobs, snap):
    lim = b.LIMITS
    if g in (0, 1) and prior.stable_split(main, jobs, snap, 0, None, lim):
        return True
    used = {jobs[name].get(k) for name in prior.RUNS if jobs[name]['stage'] not in prior.DONE
            for k in ('gpu', 'vision')}
    if g in used:
        return False
    if snap[g][0] >= lim['opportunity_cold']:
        return True
    # Below opportunity34's single-device floor, protect any viable split.
    free = {k: m for k, (m, _) in snap.items() if k not in used}
    return any(prior.fits_pair(p, v, free, lim) for p in free for v in free
               if p != v and g in (p, v) and (p != 1 or main['stage'] == 'complete'))


def blocked(g, free, own, main, jobs, snap):
    """Yield older queues' eligible starts, including their split-device windows."""
    lim = b.LIMITS
    total = free + min(own, lim['vision_peak'])
    if total < lim['cold'] or free < lim['warm'] + max(0, lim['vision_peak'] - own):
        return 'GPU memory'
    if main['stage'] != 'complete' and not main.get('complete'):
        lanes = [v for k, v in main['workers'].items() if k != 'batch'
                 and v.get('physical_gpu', v.get('gpu')) == g]
        if len(lanes) != (2 if g == 1 else 1) or not all(prior.advancing(v, lim, False) for v in lanes):
            return 'main lane waiting, starting or stale'
    active = {k: q for k, q in jobs.items() if q['stage'] not in prior.DONE}
    owners = [k for k, q in active.items() if g in (q.get('gpu'), q.get('vision'))]
    # At most one established secondary, never a split-device job or an unproven launch.
    if owners and (len(owners) != 1 or owners[0] not in prior.RUNS[2:4]
                   or not prior.advancing(active[owners[0]], lim, True)):
        return 'occupied by ' + ','.join(owners)
    for name, devices, threshold in prior.prior.native.d.BOOKS:
        q = active.get(name)
        if q and q.get('gpu') is None and q.get('preferred') in (None, g) and g in devices and total >= threshold:
            return 'reserved by ' + name
    for name, threshold in ((prior.RUNS[4], 19456 if g in (0, 3) else 24576),
                            (prior.RUNS[5], 17920 if g == 0 else 21504),
                            (prior.RUNS[6], 16896 if g == 3 else 17920)):
        if name in active and active[name].get('gpu') is None and total >= threshold:
            return 'reserved by ' + name
    other = active.get(SOURCE.name)
    if other and other.get('gpu') is None:
        # Opportunity34 skips devices occupied by P0/P1 except for its shared 0/1 split.
        credited = dict(snap)
        credited[g] = total, snap[g][1]
        if opportunity_wants(g, main, jobs, credited):
            return 'reserved by ' + SOURCE.name
    return None


def census(slot=None):
    lim = b.LIMITS
    if slot and (time.time() - slot.start > lim['max_warm_s']
                 or any(p.poll() is not None for p in slot.procs.values())):
        return {}, {'wait': 'expired or exited private service'}
    memory = next(int(s.split()[1]) for s in Path('/proc/meminfo').read_text().splitlines()
                  if s.startswith('MemAvailable:')) / 2**20
    host = dict(memory=memory, disk=shutil.disk_usage(b.R).free/2**30,
                shm=shutil.disk_usage('/dev/shm').free/2**30, load=os.getloadavg()[0])
    if any(host[k] < lim[k] for k in ('memory', 'disk', 'shm')) or host['load'] > lim['load']:
        return {}, {'wait': 'host resources', 'host': host}
    if not b.live.services.ready(14181, 'gdino'):
        return {}, {'wait': 'pinned GDINO unavailable'}
    main = read(b.MAIN/'progress.json')
    jobs = {k: read(b.R/k/'progress.json') for k in (*prior.RUNS, SOURCE.name)}
    own = 0
    if slot:
        prior.split.VISION = slot.gpu
        own = prior.split.vision_usage(slot)
    data = sp.check_output(['nvidia-smi', '--query-gpu=index,memory.free,utilization.gpu',
                            '--format=csv,noheader,nounits'], text=True, timeout=15)
    snap = {g: (m, u) for g, m, u in (map(int, line.split(',')) for line in data.splitlines())}
    allowed, reasons = {}, {}
    for g in ([slot.gpu] if slot else lim['gpu_order']):
        m, u = snap[g]
        reason = blocked(g, m, own, main, jobs, snap)
        if reason:
            reasons[g] = reason
        elif 0 <= u <= 100:
            allowed[g] = u
    return allowed, dict(host=host, sample=snap, private_mib=own, blocked=reasons)


class Lane(b.Runner):
    def status(self, stage, **info):
        status = dict(time=time.time(), pid=os.getpid(), stage=stage, current=self.active,
                      gpu=self.slot.gpu if self.slot else None, commit=self.cfg['commit'],
                      verified=len(self.done), accepted=list(self.done), total=len(ARMS), **info)
        b.save(self.root/'progress.json', status)
        print(time.ctime(), stage, self.active, status['accepted'], info, flush=True)

    def admit(self, arm):
        lim = b.LIMITS
        windows = {g: deque(maxlen=lim['window']) for g in lim['gpu_order']}
        last = 0
        while True:
            try:
                allowed, sample = census(self.slot)
            except (OSError, ValueError, KeyError, sp.SubprocessError) as exc:
                allowed, sample = {}, {'wait': repr(exc)}
            for g, w in windows.items():
                if g in allowed:
                    w.append(allowed[g])
                else:
                    w.clear()
            if self.slot and not allowed:
                self.release()
                self.status('waiting_resources', released=True, **sample)
                time.sleep(25)
                continue
            ready = [g for g, w in windows.items() if len(w) == lim['window']
                     and sum(w) <= len(w)*lim['mean_util'] and w[-1] <= lim['mean_util']]
            if ready:
                g = min(ready, key=lambda k: sum(windows[k]))
                if self.slot:
                    self.status('admitted', window=list(windows[g]), **sample)
                    return
                self.slot = Slot(self.root, g, arm, self.cfg['private_vision_no_cache'])
                self.status('private_services', window=list(windows[g]), **sample)
                self.slot.ready()
                for w in windows.values():
                    w.clear()
                continue
            if time.time()-last >= 30:
                self.status('waiting_resources', utilization={g: list(w) for g, w in windows.items() if w},
                            limit=lim['mean_util'], **sample)
                last = time.time()
            time.sleep(lim['sample_seconds'] if allowed else 15)

    def execute(self):
        row, = self.cfg['rows']
        try:
            for arm in ARMS:
                self.active = dict(uid=UID, arm=arm, attempt=1)
                path = self.root/'episodes'/'0378'/arm/'attempt_01'
                try:
                    self.admit(arm)
                    path.mkdir(parents=True)
                    self.active['run'] = str(path/'run')
                    self.status('running')
                    rec = self.slot.attempt(row, path)
                    check(rec['uid'] == UID and rec['arm'] == arm and rec['hook'] == HOOK
                          and rec['path'] == str(path/'run'), 'wrong terminal')
                    if self.done:
                        check(rec['initial_observation'] == self.done['A']['initial_observation'],
                              'initial observation mismatch')
                    self.done[arm] = rec
                    b.save(self.root/'results.json', self.done)
                    self.status('verified')
                finally:
                    self.release()
            self.active = {}
            b.write(self.root/'complete.json', self.done)
            self.status('complete')
        except BaseException:
            self.status('check_required', error=traceback.format_exc()[-1800:])
            raise


def main():
    os.nice(max(0, 19-os.nice(0)))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('commit')
    parser.add_argument('destination', nargs='?', type=Path)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--no-vision-cache', action='store_true')
    args = parser.parse_args()
    cfg = setup(args.commit, args.no_vision_cache)
    if args.check:
        print('preflight', UID, args.commit, cfg['hooks'], census(), flush=True)
        return
    check(args.destination == DEST and DEST.resolve() == DEST, 'unexpected destination')
    DEST.mkdir(mode=0o700)
    with (DEST/'lock').open('x') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        b.write(DEST/'plan.json', cfg)
        b.write(DEST/'start.json', dict(time=time.time(), pid=os.getpid(), argv=sys.argv, cwd=os.getcwd(),
                nice=os.nice(0), hardware=sp.check_output(['nvidia-smi',
                    '--query-gpu=index,name,uuid,driver_version', '--format=csv'], text=True)))
        Lane(DEST, cfg).execute()


if __name__ == '__main__':
    main()
