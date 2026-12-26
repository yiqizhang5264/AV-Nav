"""Isolated two-slot, from-reset rerun of the exact pitch92 cohort."""
import argparse
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

import ch4_guard_remaining as guard
import ch4_live92 as live
import ch4_remaining as rem
from ch4_live92 import head, read, write, require, sha
from ch4_move_lane import lines

GPUS = (0, 3)
PORTS = {0: 12000, 3: 13000}
MAIN = rem.RUNS / 'ch4_hm3dv1_guard_20261225a'
PITCH = rem.RUNS / 'ch4_pitch92_a8b3820_20261224a'
POLICY = rem.RUNS / 'worktrees/ch4-guard92-861a8f8'
BASE = 'a8b38200253ae6eeea3bfffca508b2488ef9cd2c'
OUT = rem.RUNS / 'ch4_guard92_861a8f8_20261226a'
PITCH_SHA = 'b163dc4f22956f2483a6bc7145758be8feee5459f095f80ed5142cd7f453d22a'


class Lane(guard.GuardLane):
    def vision_base(self):
        low = PORTS[self.gpu]
        return live.pair_port(range(low, low + 998, 3))


class Batch(live.Batch):
    slot_type = Lane
    resources = rem.Remaining.resources
    after_ready = rem.Remaining.after_ready

    def __init__(self, rows, prior):
        super().__init__(OUT, rows, GPUS)
        self.lookup = {v['uid']: dict(baseline_success=v['success'], baseline_spl=v['spl'])
                       for v in prior}
        self.event('batch', 'prepared')

    def admit(self, slot):
        if not slot.procs:
            for _ in range(2):
                time.sleep(2)
                if not self.resources(slot, live.services.free(slot.gpu)):
                    return False
        return super().admit(slot)

    def extra_status(self, rows, stage):
        return dict(policy_commit=guard.GUARD, hook=guard.metrics.GUARD,
                    paired_against_pitch=rem.compare(rows, self.lookup),
                    zero_trigger=sum(r['triggers'] == 0 for r in rows),
                    complete=stage == 'complete')


def prepare():
    require(sys.executable == live.PY and Path.cwd() == guard.HERE, 'wrong runtime')
    for tree in (guard.HERE, POLICY):
        require(not sp.check_output(['git','-C',str(tree),'status','--porcelain']), 'dirty checkout')
    require(head(POLICY) == guard.GUARD and
            all(sha(POLICY/'scripts'/k) == v for k,v in guard.HASHES.items()), 'policy mismatch')
    require(sha(live.HARNESS/'services.py') == guard.HARNESS_SHA, 'service harness mismatch')
    sys.path.insert(0, str(live.HARNESS))
    import services
    live.services = services
    live.POLICY, live.COMMIT, live.HOOK, live.collect = POLICY, guard.GUARD, guard.metrics.GUARD, guard.guard_collect
    rem.LIMITS.update(cold_mib=18432, warm_mib=12288)
    require(sha(PITCH/'roster.csv') == live.ROSTER and sha(PITCH/'results.jsonl') == PITCH_SHA
            and read(PITCH/'progress.json')['complete'], 'pitch snapshot')
    ref = read(MAIN/'comparison_reference.json')
    main = read(MAIN/'queue.json')
    require(main['hook'] == live.HOOK and main['commit'] == live.COMMIT and main['env'] == live.ENV
            and main['voxel_m'] == .15 and main['side_unknown_fraction'] == .005, 'main config')
    cohort = live.inventory(rem.A)
    ids = [r['episode_uid'] for r in cohort]
    prev = lines(PITCH/'results.jsonl')
    require(len(set(ids)) == len(prev) == 92 and set(ids) == {x['uid'] for x in prev}
            and not set(ids).intersection(x['episode_uid'] for x in main['rows'])
            and set(ids) == {x['uid'] for x in read(MAIN/'carryover.json')[:92]}, 'roster overlap')
    for x in prev:
        r = ref[x['uid']]
        require(x['commit'] == BASE and x['hook'] == 'ch4_key_view:install'
                and x['spec_sha256'] == r['spec_sha256'] and x['episode_sha256'] == r['canonical_sha256']
                and not r['baseline_success'], 'unpaired episode')
    rows = [ref[k] for k in ids]
    for row in rows:
        live.check_spec(row)
    require(sha(rem.REG) == rem.FILES[rem.REG] and sha(rem.MASTER) == rem.FILES[rem.MASTER], 'registry')
    meta = dict(rows=rows, commit=live.COMMIT, hook=live.HOOK, supervisor=head(guard.HERE),
                policy_path=str(POLICY), policy_sources=guard.HASHES, gpus=GPUS, seed=100,
                step_budget=500, voxel_m=.15, side_unknown_fraction=.005, env=live.ENV,
                env_per_lane={g:dict(CH4_OA_GPU=str(g), CUDA_VISIBLE_DEVICES=str(g)) for g in GPUS},
                vision_port_bases=PORTS, limits=rem.LIMITS, roster_sha=live.ROSTER,
                source=str(PITCH), paired_commit=BASE, paired_sha=PITCH_SHA,
                registry_sha=sha(rem.REG), master_sha=sha(rem.MASTER), launcher_sha=guard.HARNESS_SHA,
                python=sys.executable, pid=os.getpid(), argv=sys.argv, started=time.time(),
                model=read(live.QREF)['model'], host=rem.machine(),
                hw=sp.check_output(['nvidia-smi','--query-gpu=index,uuid,name,driver_version,memory.total',
                                    '--format=csv'], text=True))
    print(json.dumps(dict(count=len(rows), first=ids[:2], policy=live.COMMIT, previous=rem.metrics(prev),
                          gdino=services.ready(14181,'gdino'), free={g:services.free(g) for g in GPUS},
                          limits=rem.LIMITS, machine=meta['host'])),flush=True)
    return rows, prev, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    require(not OUT.exists(), 'run already exists')
    rows, prev, meta = prepare()
    if args.check:
        return
    OUT.mkdir()
    write(OUT/'queue.json', meta)
    write(OUT/'paired_reference.json', prev)
    Batch(rows, prev).run()


if __name__ == '__main__':
    main()
