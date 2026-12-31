"""Add one spare admission window to the existing joint-docking queue.

Only the scheduler runs from this checkout. Launch in the original, pinned
policy cwd with the original arguments. Keep the original lock, ledger,
receipts, retry limits, and all model / rollout code. No main-queue edits.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

GPU = 2
COLD = 15872  # MiB, idle card only, below the main 16384 MiB cold gate
WARM = 9216   # MiB after both private services reach their expected peak
MAX_UTIL = 15
POLICY = '77fb43e637cfc1510e7e83b0d081fde09c06e80c'


def permits(free, util, own, age, waiting, busy, upper, peak):
    total = free + own
    return (waiting and not busy and 0 <= age <= 150 and 0 <= util <= MAX_UTIL
            and COLD <= total < upper and free >= WARM + max(0, peak - own))


def main():
    checkout = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(Path.cwd() / 'scripts'))
    import ch4_joint28 as j
    b = j.b
    commit, folder, *options = sys.argv[1:]
    root = Path(folder).resolve()
    b.require(commit == POLICY and b.HERE == Path.cwd()
              and root.parent == b.R and root.name.startswith('ch4_joint28_')
              and options in ([], ['--check']), 'incorrect checkout or arguments')
    b.require(not subprocess.check_output(['git','status','--porcelain'],cwd=checkout),
              'scheduler is not pinned')
    original = j.census
    veto = root / 'idle2.disabled'
    qlim = j.read(b.MAIN/'queue.json')['limits']
    upper = min(16384, qlim['cold_mib'])
    state = {'scheduler': b.head(checkout), 'policy': POLICY, 'gpu': GPU,
             'cold_mib': COLD, 'warm_mib': WARM, 'upper_exclusive_mib': upper,
             'max_util': MAX_UTIL, 'pid': os.getpid(), 'time': time.time(),
             'plan_sha256': b.sha(root/'plan.json')}
    def spare(slot):
        lim = b.LIMITS
        if veto.exists() or (slot and (j.split.VISION,j.split.POLICY) != (GPU,GPU)):
            return {}
        main_status = j.read(b.MAIN/'progress.json')
        lane = main_status['workers'][str(GPU)]
        busy = any(x.get('physical_gpu', x.get('gpu')) == GPU and x.get('stage') != 'waiting_resources'
                   for k,x in main_status['workers'].items() if k != 'batch')
        for name in j.QUEUE:
            q = j.read(b.R/name/'progress.json')
            if q['stage'] not in j.DONE and GPU in (q.get('gpu'),q.get('vision')):
                busy = True
        ram = int(next(t.split()[1] for t in Path('/proc/meminfo').read_text().splitlines()
                       if t.startswith('MemAvailable:'))) / 2**20
        if (ram < lim['memory'] or os.getloadavg()[0] > lim['load']
                or b.shutil.disk_usage(b.R).free / 2**30 < lim['disk']
                or b.shutil.disk_usage('/dev/shm').free / 2**30 < lim['shm']
                or not b.live.services.ready(14181,'gdino')):
            return {}
        own = j.split.vision_usage(slot) if slot else 0
        raw = subprocess.check_output(['nvidia-smi','-i',str(GPU),
                 '--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],
                 text=True, timeout=12)
        free, util = map(int, raw.strip().split(','))
        if permits(free, util, own, time.time()-lane['t'], lane['stage']=='waiting_resources',
                   busy, upper, lim['vision_peak']):
            return {(GPU,GPU):(util,util,free,free)}
        return {}

    def census(slot=None):
        # Require two original nine-sample windows, before and after service warmup.
        return spare(slot) or original(slot)

    if options:
        cfg = j.setup(commit)
        b.require(cfg == j.read(root/'plan.json'), 'frozen plan mismatch')
        print(json.dumps(dict(state, compact=str(spare(None)), normal=str(original()))))
        return
    class LoggedRunner(j.Runner):
        def __init__(self, *args):
            super().__init__(*args)
            self.journal = root / ('idle2_%d.jsonl' % time.time_ns())
            with self.journal.open('x') as out:
                print(json.dumps(state),file=out)

        def status(self, stage, **extra):
            local = self.slot is not None and (j.split.VISION,j.split.POLICY)==(GPU,GPU)
            if local and stage in ('nonterminal_error', 'service_retry'):
                # Never repeat a nonterminal failure under the lower limit.
                if not veto.exists():
                    b.write(veto, dict(t=time.time(),current=self.active,stage=stage))
            with self.journal.open('a') as out:
                print(json.dumps(dict(t=time.time(),stage=stage,current=self.active,
                                      gpu2_only=local,**extra)),file=out)
            super().status(stage, scheduler=state['scheduler'],gpu2_only=local,**extra)
    j.census, j.Runner = census, LoggedRunner
    j.main()


if __name__ == '__main__':
    main()
