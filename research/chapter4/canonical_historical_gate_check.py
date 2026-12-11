"""Cross-check the two integration gates against preexisting independent native recordings."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from resume_episode import atomic_json, canonical_hash, file_hash


def read(p):
    return json.loads(p.read_bytes())


def first(path,cap,keys):
    return [{k:v for k,v in row.items() if k in keys} for line in path.read_bytes().splitlines()
            for row in [json.loads(line)] if row['t']<cap]


def main(runs,out):
    live=runs/'ch4_live_20261211_a'
    benchmark=runs/'ch4_baseline_output_20261212_a'
    previous32=benchmark/'previous32_reference.json'
    earlier=live/'natural_fit01/6imZUJGRUq4_36468_baseline/attempt_001'
    current32=benchmark/'fit32_pair_b/comparison.json'
    current56=runs/'ch4_canonical_2000_20261212/canonical_gate/comparison.json'
    plan=dict(source32=str(previous32),hash32=file_hash(previous32),
              source56=str(earlier),hash56={f:file_hash(earlier/f) for f in ['identity.json','launch.json','outcome.json','prefix.jsonl','draws.jsonl']},
              current32=str(current32),current56=str(current56),
              rationale='Older b09f095 baseline full trajectory has paired seeds and sensor traces. Current canonical 52dd9ab adds request caller/error logging and optional disabled initial fork. Compare only common fields and first 56 steps, never full vs truncated terminal metrics.')
    out.mkdir(exist_ok=True)
    registration=out/'registration.json'
    if registration.exists() and read(registration)!=plan:raise RuntimeError('Prior reference changed')
    if not registration.exists():atomic_json(registration,plan)
    fields={'t','pre','gps','action'}
    draw_fields={'t','request','occurrence','seed','model','answer_sha256'}
    sensors=first(earlier/'prefix.jsonl',56,fields)
    draws=first(earlier/'draws.jsonl',56,draw_fields)
    if len(sensors)!=56 or not draws:raise ValueError('Incomplete earlier training trajectory')
    witness=dict(expected_32_from_83=hashlib.sha256(bytes(s['action'] for s in sensors[:32])).hexdigest(),
                 expected_56_actions=hashlib.sha256(bytes(s['action'] for s in sensors)).hexdigest(),
                 expected_56_inputs_actions=canonical_hash(sensors),expected_56_requests=canonical_hash(draws),
                 expected_56_draw_steps=[r['t'] for r in draws],earlier_native_terminal_steps=read(earlier/'outcome.json')['steps'])
    old32=read(previous32)
    witness['earlier_32_recordings_agree_with_first32_of_83']=all(old32[k]['action_sha256']==witness['expected_32_from_83'] for k in ['baseline','sham'])
    if not (out/'previous_expected.json').exists():atomic_json(out/'previous_expected.json',witness)
    while not current32.is_file():time.sleep(20)
    new=read(current32)
    # The older reference registry binds the raw outcome but omits its step count.
    for ref in old32.values():
        outcome=Path(ref['path'])/'outcome.json'
        if file_hash(outcome)!=ref['outcome_sha']:raise ValueError('Archived comparison outcome changed')
        ref['steps']=read(outcome)['steps']
    report={mode:{name:{k:new[mode][k]==ref[k] for k in ['action_sha256','action_mode_sha256','metrics','steps']}
                  for name,ref in old32.items() if name in ('baseline','sham')} for mode in ['native','compact']}
    if not (out/'compact32.json').exists():atomic_json(out/'compact32.json',dict(checks=report,source=file_hash(current32),previous=file_hash(previous32)))
    while not current56.is_file():time.sleep(20)
    gate=read(current56)
    results={}
    if 'native' in gate:
        for kind in ('native','compact'):
            folder=Path(gate[kind])
            now=first(folder/'prefix.jsonl',56,fields)
            requests=first(folder/'draws.jsonl',56,draw_fields)
            results[kind]=dict(stage='completed',step_count=len(now),sensor_and_action=now==sensors,requests=requests==draws,
                               first_sensor_diff=next((i for i,(x,y) in enumerate(zip(now,sensors)) if x!=y),None),
                               identity=read(folder/'identity.json')==read(earlier/'identity.json'),
                               common_request_stream_sha=canonical_hash(requests),source=str(folder))
    else:
        results['baseline_gate_status']=gate
    if not (out/'canonical56.json').exists():atomic_json(out/'canonical56.json',dict(checks=results,
               gate_sha=file_hash(current56),previous_plan_sha=file_hash(registration)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();main(a.runs,a.out)
