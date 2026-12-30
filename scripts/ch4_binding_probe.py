"""One reset with the frozen terminal audit and private, split-device services."""
from collections import deque
import os
import shutil
import subprocess
import time

import ch4_spare_probe as spare

probe, b = spare.probe, spare.b
VISION, POLICY = 0, 2
HOOK = 'ch4_binding_live:install'
FINISHED = ('complete', 'needs_audit', 'interrupted')


def prepare(commit, uid):
    cfg = spare.prepare(commit, uid)
    b.HOOKS['B'] = cfg['hooks']['B'] = HOOK
    b.PORTS = range(17100, 17997, 3)
    cfg.update(port_range=[b.PORTS.start, b.PORTS.stop],
               devices=dict(vision=VISION, policy=POLICY, orientation=POLICY, qwen='cpu'))
    for name in ('ch4_binding_live.py', 'ch4_binding_probe.py'):
        cfg['sources'][name] = b.sha(b.HERE / 'scripts' / name)
    # Both GPUs are required simultaneously. Memory limits are in MiB.
    b.LIMITS.update(gpu_order=[VISION, POLICY], main_lanes={'0': 1, '2': 1},
                    cold=11776, warm=5120, vision_peak=6400, policy_free=12288,
                    reserve_assoc=22528, mean_util={'0': 70, '2': 60},
                    window=9, sample_seconds=5)
    return cfg


class Split(b.Private):
    def ready(self):
        b.require(self.gpu == POLICY, 'wrong policy GPU')
        # Slot.ready only starts the private services. The frozen launcher
        # clears CUDA for Qwen. Slot.attempt later uses the restored device.
        try:
            self.gpu = VISION
            self.env['CUDA_VISIBLE_DEVICES'] = str(VISION)
            super().ready()
        finally:
            self.gpu = POLICY
            self.env.update(CUDA_VISIBLE_DEVICES=str(POLICY), CH4_OA_GPU=str(POLICY))


def vision_usage(slot):
    ports = b.read(slot.vision / 'plan.json')['ports']
    groups = {v['pid'] for v in ports.values() if v.get('gpu') == VISION and 'pid' in v}
    if set(ports) != {'yolov7', 'sam'} or len(groups) != 2:
        raise ValueError('unexpected vision services')
    data = subprocess.check_output(['nvidia-smi', '-i', str(VISION),
                                    '--query-compute-apps=pid,used_memory',
                                    '--format=csv,noheader,nounits'], text=True, timeout=15)
    seen, total = set(), 0
    for line in data.splitlines():
        pid, amount = map(int, line.split(','))
        try:
            group = pid if pid in groups else os.getpgid(pid)
        except ProcessLookupError:
            continue
        if group in groups:
            seen.add(group)
            total += amount
    if seen != groups:
        raise ValueError('private GPU memory ownership not verified')
    return total


def census(slot=None):
    lim = b.LIMITS
    free = lambda path: shutil.disk_usage(path).free / 2**30
    ram = next(int(s.split()[1]) for s in b.Path('/proc/meminfo').read_text().splitlines()
               if s.startswith('MemAvailable:')) / 2**20
    if (ram < lim['memory'] or free(b.R) < lim['disk'] or free('/dev/shm') < lim['shm']
            or os.getloadavg()[0] > lim['load'] or not b.live.services.ready(14181, 'gdino')):
        return {}
    main, init, assoc = [b.read(d / 'progress.json') for d in
                         (b.MAIN, b.INIT, b.R / 'ch4_assoc20_20261229a')]
    devices = lim['gpu_order']
    for queue in (init, assoc):
        if queue['stage'] in FINISHED:
            continue
        if queue.get('gpu') in devices or queue['stage'] not in ('running', 'waiting_resources'):
            return {}
    if not main.get('complete') and main['stage'] != 'complete':
        for g in devices:
            lanes = [v for k, v in main['workers'].items() if k != 'batch' and
                     v.get('physical_gpu', v.get('gpu')) == g]
            if len(lanes) != lim['main_lanes'][str(g)] or any(
                    x['stage'] != 'running' or time.time() - x['t'] < lim['main_age'] for x in lanes):
                return {}
    own = vision_usage(slot) if slot else 0
    info = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free,utilization.gpu',
                                    '--format=csv,noheader,nounits'], text=True, timeout=20)
    snapshot = {}
    for line in info.splitlines():
        g, m, u = map(int, line.split(','))
        if g in devices:
            snapshot[g] = dict(free=m, util=u, private=own if g == VISION else 0)
    if len(snapshot) != 2:
        return {}
    v, p = snapshot[VISION]['free'], snapshot[POLICY]['free']
    # Credit only our own CUDA contexts. Reserve space for their remaining
    # growth through first inference and leave the policy card untouched.
    if (p < lim['policy_free'] or v + own < lim['cold']
            or v < lim['warm'] + max(0, lim['vision_peak'] - own)):
        return {}
    if init['stage'] == 'waiting_resources' and v + own >= lim['reserve_init']:
        return {}
    if assoc['stage'] == 'waiting_resources' and any(
            assoc.get('preferred') in (None, g) and available >= lim['reserve_assoc']
            for g, available in ((VISION, v + own), (POLICY, p))):
        return {}
    return snapshot


class BindingProbe(probe.Probe):
    def admit(self, preferred):
        lim = b.LIMITS
        samples = deque(maxlen=lim['window'])
        last = 0
        while True:
            if self.slot and (time.time() - self.slot.start > b.live.LEASE - 4*3600 or
                              any(p.poll() is not None for p in self.slot.procs.values())):
                self.release()
                samples.clear()
            try:
                snapshot = census(self.slot)
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                print('resource sample', repr(exc), flush=True)
                snapshot = {}
            if not snapshot:
                samples.clear()
                if self.slot:
                    self.release()
                    self.status('waiting_resources', sample={}, released=True)
                    time.sleep(20)
                    continue
            else:
                samples.append(snapshot)
            if len(samples) == lim['window'] and all(
                    sum(s[g]['util'] for s in samples) < len(samples)*lim['mean_util'][str(g)]
                    for g in lim['gpu_order']):
                if self.slot:
                    self.status('admitted', samples=list(samples))
                    return
                self.slot = Split(self.root, POLICY)
                self.status('private_services', samples=list(samples))
                try:
                    self.slot.ready()
                except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
                    self.status('service_retry', error=repr(exc))
                    self.release()
                    time.sleep(80)
                samples.clear()
                continue
            if time.time() - last > 180:
                self.status('waiting_resources', sample=snapshot, consecutive=len(samples))
                last = time.time()
            time.sleep(lim['sample_seconds'])


if __name__ == '__main__':
    probe.prepare = prepare
    probe.Probe = BindingProbe
    b.census = census
    probe.main()
