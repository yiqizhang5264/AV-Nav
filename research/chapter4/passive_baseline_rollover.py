"""Add a separately sealed observation stream at a task boundary only after the three-way real-policy gate."""
import argparse
import atexit
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import time

from resume_episode import atomic_json, canonical_hash, file_hash


SELF = Path(__file__).resolve()
HOOK = SELF.with_name('passive_native_evidence.py')
ROOT_DIGEST = 'abce80ddc3870cea5ed111b7c2b959bb5ed2bf3e445b6a3e6ac9b9019c13170a'


def read(path):
    return json.loads(path.read_bytes())


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def child(frozen, native_source, dst, arm, cap, mode):
    if mode != 'compact' or arm != 'baseline' or cap != 500:
        raise ValueError('Passive production collector requires the registered full compact baseline')
    sys.path.insert(0, str(frozen.parent))
    import diagnostic_output
    collector = load(HOOK, 'frozen_passive_native')
    previous = diagnostic_output.install
    def instrument(requested_mode):
        undo = previous(requested_mode)
        atexit.register(collector.install(dst))
        return undo
    diagnostic_output.install = instrument
    try:
        load(frozen, 'canonical_recoverable').child(native_source, dst, arm, cap, mode)
    finally:
        diagnostic_output.install = previous


def dispatch(frozen, args):
    sys.path.insert(0, str(frozen.parent))
    original = subprocess.run
    def intercept(cmd, *pos, **kw):
        if isinstance(cmd,list) and len(cmd)>5 and cmd[2:4]==[str(frozen),'worker']:
            actual=[*cmd[:2],str(SELF),'worker',str(frozen),*cmd[4:]]
            slot=Path(cmd[5])
            with (slot/'passive_worker_launch.json').open('x') as f:
                json.dump(dict(nominal_compact=cmd,actual_with_sidecar=actual,
                               hook_sha=file_hash(HOOK),launcher_sha=file_hash(SELF),origin_sha=file_hash(frozen)),f)
            return original(actual,*pos,**kw)
        return original(cmd,*pos,**kw)
    subprocess.run=intercept
    try:
        sys.argv=[str(frozen),*args]
        runpy.run_path(str(frozen),run_name='__main__')
    finally:
        subprocess.run=original


def additional_receipt(slot):
    d=slot/read(slot/'completed.json')['attempt']
    if not (d/'passive_worker_launch.json').is_file():
        return  # A previous legitimate compact-only completion, recorded in the handover.
    prove=read(d/'passive_schema.json')
    rows=[json.loads(l) for l in (d/'passive_native.jsonl').read_bytes().splitlines()]
    outcome=read(d/'outcome.json')
    if len(rows)!=prove['steps'] or len(rows)!=outcome['steps'] or prove['exceptions'] or prove['code_sha256']!=file_hash(HOOK):
        raise ValueError('Incomplete or unregistered observational sidecar')
    native_steps=re.findall(r'Step: (\d+) \| Mode: ([^|]+) \| Action: (\d+)',(d/'worker.log').read_text(errors='replace'))
    expected=[(str(row['t']),row['mode'],str(action)) for row,action in zip(rows,outcome['actions'])]
    if native_steps!=expected or any(not row['target_filters'] or row['map_nonempty']!=bool(row['map_size']) for row in rows):
        raise ValueError('Sidecar disagrees with native action clock or state')
    names=['passive_native.jsonl','passive_schema.json','passive_worker_launch.json','prefix.jsonl','draws.jsonl']
    receipt=dict(attempt=d.name,frames=len(rows),files={n:file_hash(d/n) for n in names},canonical=file_hash(slot/'canonical_completed.json'))
    file=slot/'passive_completed.json'
    if file.exists():
        if read(file)!=receipt:raise ValueError('Previously sealed sidecar changed')
    else:atomic_json(file,receipt)


def certified(out):
    report=out/'passive_gate/comparison.json'
    if not report.is_file():return None
    r=read(report)
    if not r.get('passed'):return False
    if (not all(r['vs_native']['checks'].values()) or not all(r['vs_compact']['checks'].values()) or
            not all(r['sidecar_checks'].values()) or r['vs_native']['requests']<1):
        raise ValueError('Three-way gate failed consistency check')
    plan=out/'passive_gate/plan.json'
    if file_hash(plan)!=r['plan_sha'] or read(plan)['passive_sha']!=file_hash(HOOK):
        raise ValueError('Passive integration gate source changed')
    if file_hash(out/'canonical_gate/comparison.json')!=r['prior_sha']:raise ValueError('Canonical gate changed')
    gate_arm=Path(r['vs_native']['compact'])
    if file_hash(gate_arm/'passive_native.jsonl')!=r['passive_sha'] or file_hash(gate_arm/'passive_schema.json')!=r['schema_sha']:
        raise ValueError('Gate sidecar artifacts changed')
    return True


def rollover(out):
    plan=read(out/'registry.json')
    if file_hash(out/'registry.json')!=ROOT_DIGEST or canonical_hash(plan['queue'])!=plan['queue_sha']:
        raise ValueError('Canonical registry differs')
    impl=plan['signature']['implementation']; frozen,=[Path(p) for p in impl if Path(p).name=='recoverable_native.py']
    if file_hash(frozen)!=impl[str(frozen)]:raise ValueError('Canonical launcher changed')
    command=frozen.with_name('canonical_baseline_queue.py')
    overlay=out/'passive_rollover';overlay.mkdir(exist_ok=True)
    registration=dict(registry_sha=ROOT_DIGEST,queue_sha=plan['queue_sha'],scheduler_sha=file_hash(command),
                      native_launcher=str(frozen),native_launcher_sha=file_hash(frozen),
                      overlay_sha=file_hash(SELF),passive_sha=file_hash(HOOK),
                      policy='existing compact-only completions are reused, unfinished original slots are visited in the original order; observational source sealed independently per episode',
                      activation='Only after native, compact, compact with optional sensor all match including nonempty real Qwen requests.')
    with (overlay/'owner.lock').open('a+') as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        file=overlay/'plan.json'
        if file.exists() and read(file)!=registration:raise ValueError('Observer enrollment differs')
        if not file.exists():atomic_json(file,registration)
        while certified(out) is None:time.sleep(25)
        if not certified(out) or (out/'complete.json').exists():return
        receipt=file_hash(out/'passive_gate/comparison.json')
        control=out/'pause.request';token='finish current episode, requested by paired-gate '+receipt
        # Honor an independent user's pause. Never remove another process's signal.
        if control.exists() and control.read_text()!=token:return
        if not control.exists():
            with control.open('x') as f:f.write(token)
        # The old controller returns at a normal inter-episode boundary and closes this lock.
        with (out/'supervisor.lock').open('a+') as pending:
            fcntl.flock(pending,fcntl.LOCK_EX)
            if (out/'complete.json').exists():return
            if control.read_text()!=token:raise RuntimeError('Separate pause requested')
            preserved=overlay/f'pause_consumed_{time.time_ns()}.txt'
            control.rename(preserved)
            original_slots=sorted(p.parent.name for p in (out/'slots').glob('*/canonical_completed.json') if not (p.parent/'passive_completed.json').exists())
            atomic_json(overlay/f'handover_{time.time_ns()}.json',dict(unchanged_compact_only=original_slots,
                        verified_three_way=receipt,source_registry=ROOT_DIGEST))
        sys.path.insert(0,str(frozen.parent))
        queue=load(command,'existing_canonical_schedule')
        native_run=subprocess.run
        native_seal=queue.seal_trial
        def with_sidecar(cmd,*pos,**kw):
            if isinstance(cmd,list) and len(cmd)>5 and cmd[2]==str(frozen):
                return native_run([*cmd[:2],str(SELF),'dispatch',str(frozen),*cmd[3:]],*pos,**kw)
            return native_run(cmd,*pos,**kw)
        def with_additional_receipt(slot,spec):
            proof=native_seal(slot,spec)
            additional_receipt(slot)
            return proof
        subprocess.run=with_sidecar
        queue.seal_trial=with_additional_receipt
        try:queue.scheduler(out,0)
        finally:subprocess.run=native_run


if __name__=='__main__':
    if sys.argv[1]=='worker':
        child(Path(sys.argv[2]),Path(sys.argv[3]),Path(sys.argv[4]),sys.argv[5],int(sys.argv[6]),sys.argv[7])
    elif sys.argv[1]=='dispatch':
        dispatch(Path(sys.argv[2]),sys.argv[3:])
    else:
        ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('out',type=Path)
        rollover(ap.parse_args().out)
