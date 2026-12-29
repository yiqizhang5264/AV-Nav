"""Isolated, single-arm reset probe using the same private services and terminal audit as assoc20."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

# This import pins the audit and service supervisor before importing policy modules.
import ch4_assoc20 as batch


class Probe(batch.Runner):
    def status(self, stage, **info):
        state = dict(stage=stage, time=time.time(), pid=os.getpid(),
                     uid=self.cfg['rows'][0]['episode_uid'], commit=self.cfg['commit'],
                     current=self.active, gpu=self.slot.gpu if self.slot else None, **info)
        batch.save(self.root / 'progress.json', state)
        print(time.ctime(), stage, self.active, info, flush=True)


def prepare(commit, uid):
    # The other two paired evaluations admit only on GPUs 0, 2 and 3.
    batch.LIMITS.update(gpu_order=[1], main_lanes=2, main_age=90, mean_util=70)
    batch.PORTS = range(16002, 16998, 3)
    batch.HOOKS['B'] = 'ch4_revoke_live:install'
    cfg = batch.setup(commit)
    matches = [r for r in cfg['rows'] if r['episode_uid'] == uid]
    batch.require(len(matches) == 1, 'expected one frozen audit episode')
    cfg.update(rows=[dict(matches[0], order='B')], hooks={'B': batch.HOOKS['B']},
               ordering='one reset, arm B only, no paired batch submission')
    for name in ('ch4_revoke_live.py', 'ch4_revoke_probe.py', 'ch4_assoc20.py'):
        cfg['sources'][name] = batch.sha(batch.HERE / 'scripts' / name)
    return cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('commit')
    parser.add_argument('uid')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    batch.require(root.parent == batch.R and root.name.startswith('ch4_'), 'unsafe run path')
    cfg = prepare(args.commit, args.uid)
    if args.check:
        print('preflight', args.uid, args.commit, cfg['hooks'], cfg['limits'], batch.census(False))
        return
    if root.exists():
        batch.require((root / 'plan.json').is_file() and batch.read(root / 'plan.json') == cfg,
                      'refusing to enter an unrelated or unplanned directory')
    else:
        root.mkdir()
    with (root / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (root / 'plan.json').exists():
            batch.write(root / 'plan.json', cfg)
        batch.require(batch.read(root / 'plan.json') == cfg, 'resume config changed')
        if (root / 'result.json').exists():
            print('already verified', batch.read(root / 'result.json'))
            return
        hardware = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,name,uuid,driver_version', '--format=csv'], text=True)
        batch.write(root / ('start_%d.json' % time.time_ns()), dict(
            time=time.time(), argv=sys.argv, cwd=os.getcwd(), pid=os.getpid(), hardware=hardware))
        runner = Probe(root, cfg)
        try:
            try:
                # submit checks previous exit records and never repeats a terminal, even
                # if its model receipt audit failed. No batch queue or aggregate is touched.
                record = runner.submit(cfg['rows'][0], 'B', 1)
                batch.require(record['uid'] == args.uid and record['arm'] == 'B'
                              and record['hook'] == cfg['hooks']['B'], 'unexpected result')
            finally:
                runner.release()
            batch.write(root / 'result.json', record)
            runner.status('complete', result=record)
        except BaseException:
            runner.status('check_required', error=traceback.format_exc()[-1000:])
            raise


if __name__ == '__main__':
    main()
