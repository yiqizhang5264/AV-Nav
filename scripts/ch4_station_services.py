"""Dedicated, temporary services for a controlled station branch.

  ch4_station_services.py SERVICE_DIR --gpu N --serve-only
  ch4_station_services.py NEW_DIR --reuse SERVICE_DIR --run RUN --rebuild MAP --step N --slot C
  touch SERVICE_DIR/release.request

Use --gpu N in place of --reuse for a one-shot run. Extra flags after --
go directly to ch4_station_branch.py. A failed reuse client never owns or
shuts down the services. All outputs must be new.
"""
import argparse
import os
from pathlib import Path
import sys
import time
from urllib.parse import urlparse

import ch4_live92 as batch
from ch4_occlusion_trial import check_resources, vision_ports


HERE = Path(__file__).resolve().parent


def endpoints(chat, vision):
    q = batch.read(chat / 'ready.json')['env']
    v = batch.read(vision / 'ready.json')['env']
    url = urlparse(q['OPENAI_BASE_URL'])
    batch.require(url.hostname == '127.0.0.1' and url.scheme == 'http' and url.port
                  and q['BELIEFMAPNAV_LLM_MODEL'] == 'Qwen/Qwen3.5-9B', 'expected private Qwen')
    env = {k: str(v[k]) for k in ('YOLOV7_PORT', 'SAM_PORT', 'GROUNDING_DINO_PORT', 'BLIP2ITM_PORT')}
    env.update(OPENAI_BASE_URL=q['OPENAI_BASE_URL'], BELIEFMAPNAV_LLM_MODEL=q['BELIEFMAPNAV_LLM_MODEL'],
               CH4_QWEN_PORT=str(url.port))
    return env


def branch(root, args, ready, extras):
    gpu = ready['gpu']
    chat, vision = Path(ready['chat']), Path(ready['vision'])
    env = batch.Slot(root, gpu).env
    settings = endpoints(chat, vision)
    batch.require(settings == ready['endpoints'] and all(
        batch.sha(Path(k)/'plan.json') == v for k, v in ready['plans'].items()),
        'service configuration changed')
    env.update(settings, OPENAI_API_KEY='local')
    entry = HERE / 'ch4_station_branch.py'
    cmd = [batch.PY, '-Bu', str(entry), '--run', str(args.run.resolve(strict=True)),
           '--rebuild', str(args.rebuild.resolve(strict=True)), '--out', str(root/'branch'),
           '--chat', str(chat), '--vision', str(vision), '--step', str(args.step), '--slot', args.slot,
           *extras]
    first = max([0] + [int(x.stem.split('_')[1]) for x in chat.glob('call_*.json')]) + 1
    batch.write(root/'launch.json', dict(cmd=cmd, commit=batch.head(batch.POLICY), t=time.time(),
                first_chat_call=first, script_sha256=batch.sha(entry), services=ready))
    proc = batch.launch(cmd, env, root/'launch.log')
    batch.write(root/'pid.json', dict(pid=proc.pid))
    return proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('root', type=Path)
    gpu = parser.add_mutually_exclusive_group(required=True)
    gpu.add_argument('--gpu', type=int)
    gpu.add_argument('--reuse', type=Path)
    parser.add_argument('--serve-only', action='store_true')
    parser.add_argument('--seconds', type=int, default=3600)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--rebuild', type=Path)
    parser.add_argument('--step', type=int)
    parser.add_argument('--slot', choices=list('ABC'))
    argv = sys.argv[1:]
    boundary = argv.index('--') if '--' in argv else len(argv)
    args = parser.parse_args(argv[:boundary])
    extras = argv[boundary+1:]
    if args.serve_only and (args.reuse or extras):
        parser.error('--serve-only requires --gpu and no extra branch arguments')
    if not args.serve_only and None in (args.run, args.rebuild, args.step, args.slot):
        parser.error('a branch requires --run, --rebuild, --step and --slot')
    if args.gpu is not None and args.gpu < 0 or not 0 < args.seconds < batch.LEASE - 900:
        parser.error('invalid device or lease')
    import fcntl
    batch.require(Path(batch.__file__).resolve().parent == HERE, 'wrong batch implementation')
    batch.POLICY, batch.pair_port = HERE.parent, vision_ports
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    commit = batch.head(batch.POLICY)
    batch.write(root/'trial.json', dict(t=time.time(), commit=commit, gpu=args.gpu, pid=os.getpid(),
                argv=sys.argv, env=batch.ENV, script_sha256=batch.sha(Path(__file__))))
    owner = None
    result = {}
    try:
        if args.reuse:
            parent = args.reuse.resolve(strict=True)
            with (parent/'client.lock').open('r') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                ready = batch.read(parent/'ready.json')
                batch.require(not (parent/'release.request').exists() and not (parent/'exit.json').exists()
                              and time.time() < ready['expires'], 'lease closed')
                os.kill(ready['pid'], 0)
                check_resources(root, ready['gpu'], warm=True)
                result['worker_exit'] = branch(root, args, ready, extras)
        else:
            check_resources(root, args.gpu)
            owner = batch.Slot(root, args.gpu)
            owner.ready()
            check_resources(root, args.gpu, warm=True)
            ready = dict(gpu=args.gpu, pid=os.getpid(), commit=commit,
                         chat=str(owner.chat), vision=str(owner.vision),
                         endpoints=endpoints(owner.chat, owner.vision),
                         plans={str(d):batch.sha(d/'plan.json') for d in owner.procs})
            if args.serve_only:
                ready['expires'] = time.time()+args.seconds
                with (root/'client.lock').open('x') as lock:
                    batch.write(root/'ready.tmp', ready)
                    (root/'ready.tmp').rename(root/'ready.json')
                    print('READY', root/'ready.json', flush=True)
                    while time.time() < ready['expires'] and not (root/'release.request').exists():
                        batch.require(all(p.poll() is None for p in owner.procs.values()), 'service exited')
                        time.sleep(2)
                    # Let any in-flight trial finish before releasing our private processes.
                    fcntl.flock(lock, fcntl.LOCK_EX)
            else:
                result['worker_exit'] = branch(root, args, ready, extras)
        batch.require(batch.head(batch.POLICY)==commit, 'checkout moved')
        return result.get('worker_exit', 0)
    except BaseException as exc:
        result['error'] = repr(exc)
        raise
    finally:
        procs = owner.procs.copy() if owner else {}
        try:
            if owner:
                owner.stop()
        finally:
            result['service_exits'] = {k.name:p.poll() for k,p in procs.items()}
            batch.write(root/'exit.json', dict(t=time.time(), **result))


if __name__ == '__main__':
    sys.exit(main())
