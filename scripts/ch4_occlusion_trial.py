"""One unforced Habitat trial with private local chat and vision services."""
import argparse
import os
from pathlib import Path
import random
import shutil
import socket
import subprocess
import sys
import time

import ch4_live92 as batch


HERE = Path(__file__).resolve().parent
HOOK = 'ch4_occlusion:install'


def vision_ports():
    # The concurrent HM3D queue allocates from 15000 upward.
    for base in random.SystemRandom().sample(range(12000, 14000, 3), 150):
        try:
            with socket.socket() as a, socket.socket() as b:
                a.bind(('127.0.0.1', base + 1))
                b.bind(('127.0.0.1', base + 2))
                return base
        except OSError:
            continue
    raise RuntimeError('no free vision port pair')


def check_resources(root, gpu, warm=False):
    free = int(subprocess.check_output(['nvidia-smi', '-i', str(gpu),
               '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True))
    ram = next(int(s.split()[1]) for s in Path('/proc/meminfo').read_text().splitlines()
               if s.startswith('MemAvailable:')) / 2**20
    disk = shutil.disk_usage(root).free / 2**30
    load = os.getloadavg()[0]
    batch.write(root / ('warm.json' if warm else 'cold.json'),
                dict(t=time.time(), gpu_free_mib=free, ram_gib=ram, disk_gib=disk, load_1m=load))
    batch.require(free >= (10240 if warm else 16384) and ram >= 56 and disk >= 160 and load < 112,
                  'insufficient headroom for one extra worker')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--gpu', type=int, required=True)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--region-priority', action='store_true')
    mode.add_argument('--measured-pose', action='store_true')
    mode.add_argument('--grounded', action='store_true')
    mode.add_argument('--guarded-key-view', action='store_true')
    mode.add_argument('--key-view', action='store_true',
                      help='Use the key-feature visibility hook from reset, without a designated station.')
    args = parser.parse_args()
    hook='ch4_occlusion:install_regions' if args.region_priority else HOOK
    if args.measured_pose:hook='ch4_occlusion:install_measured'
    if args.grounded:hook='ch4_occlusion:install_grounded'
    if args.key_view:hook='ch4_key_view:install'
    if args.guarded_key_view:hook='ch4_review_guard:install'
    root, spec = args.root.resolve(), args.spec.resolve(strict=True)
    data = batch.read(spec)
    uid = f"{data['scene']}:{data['row_index']}"
    batch.require(data['initial_fork'] is None and data['step_budget'] == 500 and
                  data['seed'] == 100 and args.gpu >= 0, 'invalid reset trial')
    batch.require(Path(batch.__file__).resolve().parent == HERE, 'wrong service launcher')
    batch.POLICY, batch.pair_port = HERE.parent, vision_ports
    if args.guarded_key_view:
        # Do not dispatch orientation inference to an unrelated GPU/queue.
        batch.ENV=dict(batch.ENV,CH4_OA_GPU=str(args.gpu))
    commit, digest = batch.head(batch.POLICY), batch.sha(spec)
    hook_sha = batch.sha(HERE / (hook.split(':')[0] + '.py'))
    root.mkdir(parents=True, exist_ok=True)
    batch.require(not any(root.iterdir()), 'trial directory must be empty')
    batch.write(root / 'trial.json', dict(uid=uid, started=time.time(), pid=os.getpid(),
                cmd=[sys.executable, '-Bu', *sys.argv], commit=commit, spec=str(spec),
                spec_sha256=digest, hook=hook, hook_sha256=hook_sha, env=batch.ENV,
                gpu=args.gpu, episode_sha256=data['canonical_episode_sha256'],
                shard_sha256=data['shard_sha256']))
    slot = batch.Slot(root, args.gpu)
    run = root / 'run'
    status = dict(uid=uid, terminal=False)
    try:
        check_resources(root, args.gpu)
        slot.ready()
        check_resources(root, args.gpu, warm=True)
        cmd = [batch.PY, '-Bu', 'scripts/ch4_single_env.py', str(run), '--spec', str(spec),
               '--services', str(slot.chat), '--vision-services', str(slot.vision),
               '--gpu', str(args.gpu), '--voxel', '.15', '--hook', hook]
        batch.write(root / 'launch.json', dict(t=time.time(), cmd=cmd, commit=commit))
        proc = batch.launch(cmd, slot.env, root / 'launch.log')
        batch.write(root / 'pid.json', dict(pid=proc.pid))
        status['worker_exit'] = proc.wait()
        batch.require(status['worker_exit'] == 0, 'worker failed, see launch.log and run/worker.log')
        receipt = batch.read(run / 'single_env.json')
        result = batch.read(run / 'executed.json')
        batch.require(result['uid'] == uid and receipt['spec_sha256'] == digest and
                      receipt['hook_sha256'] == hook_sha and receipt['hook'] == hook and
                      batch.head(batch.POLICY) == commit, 'trial identity changed')
        status.update(terminal=True, steps=result['steps'], metrics=result['metrics'],
                      executed_sha256=result['executed_sha256'])
        print('TERMINAL', status, flush=True)
    except BaseException as exc:
        status['error'] = repr(exc)
        raise
    finally:
        services = slot.procs.copy()
        try:
            slot.stop()
        finally:
            status['service_exits'] = {k.name: p.poll() for k, p in services.items()}
            batch.write(root / 'exit.json', dict(t=time.time(), **status))


if __name__ == '__main__':
    main()
