"""Certify the optional low-score sidecar against both actual output controls."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from canonical_output_gate import compare, jsonlines, read
from resume_episode import atomic_json, file_hash
from service_generation import immutable_hash, resolve_service


def evaluate(native, compact, passive):
    native_pair = compare(native, passive)
    compact_pair = compare(compact, passive)
    checks = dict(compact_pair['checks'])
    checks['suppression'] = read(compact/'output_trace.json')['suppressed'] == read(passive/'output_trace.json')['suppressed'] > 0
    compact_pair.update(checks=checks, passed=all(checks.values()))
    sidecar = jsonlines(passive/'passive_native.jsonl')
    prefix = jsonlines(passive/'prefix.jsonl')
    state = read(passive/'output_trace.json')['records']
    schema = read(passive/'passive_schema.json')
    filters = [f for item in sidecar for f in item['target_filters']]
    weak = [score for f in filters for score in f['logits'] if score < f['threshold']]
    updates = [u for item in sidecar for u in item['map_updates']]
    side_checks = dict(
        generated_frames=len(sidecar)==len(state)==len(prefix)==schema['steps'] and not schema['exceptions'],
        consecutive_clock=all(v['t']==p['t']==t for t,(v,p) in enumerate(zip(sidecar,prefix))),
        native_mode_cloud=all(v['mode']==s['mode'] and v['map_nonempty']==s['target_detected']
                              and v['map_nonempty']==bool(v['map_size']) for v,s in zip(sidecar,state)),
        target_score_passes=all(v['target_filters'] for v in sidecar),
        classified_boxes=all(len(f['boxes'])==len(f['logits'])==len(f['phrases'])
                             and set(f['phrases'])<=set(f['target_classes']) for f in filters),
        observed_weak_detection=bool(weak), observed_real_map_call=bool(updates),
        observed_real_best=any(v['best_objects'] for v in sidecar),
        observed_actual_approach=any(g['use']=='native_object_approach' for v in sidecar for g in v['goals_used']),
        native_append_counts=all(u['after']-u['before']==u['appended_native_range_flag_one']+u['appended_other_range_flag']
                                 for u in updates))
    return dict(passed=native_pair['passed'] and compact_pair['passed'] and all(side_checks.values()),
                vs_native=native_pair,vs_compact=compact_pair,sidecar_checks=side_checks,
                source_filters=len(filters),prethreshold_weak_scores=len(weak),map_calls=len(updates),
                passive_sha=file_hash(passive/'passive_native.jsonl'),schema_sha=file_hash(passive/'passive_schema.json'),
                sidecar_bytes=(passive/'passive_native.jsonl').stat().st_size)


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    plan=dict(prior_gate=str(a.canonical_gate),probe_sha=file_hash(a.probe),passive_sha=file_hash(a.probe.with_name('passive_native_evidence.py')),
              canonical_runner=str(a.runner),runner_sha=file_hash(a.runner),services=immutable_hash(a.services),
              fit_case='6imZUJGRUq4:36468',steps=56,policy_gpu=3,render_gpu=2,lock=str(a.lock),
              protocol='Reuse exact 56-step native+compact references only after nonempty seeded-Qwen comparison passes. Queue once on the shared lock.')
    plan_file=a.out/'plan.json'
    if plan_file.exists() and read(plan_file)!=plan:raise ValueError('Passive plan differs')
    if not plan_file.exists():atomic_json(plan_file,plan)
    report=a.out/'comparison.json'
    if report.exists():return
    while not a.canonical_gate.is_file():time.sleep(30)
    comparison=read(a.canonical_gate)
    if not comparison.get('passed'):
        atomic_json(report,dict(passed=False,reason='original diagnostic output validation failed',prior_sha=file_hash(a.canonical_gate)))
        return
    native, compact=(Path(comparison[k]) for k in ('native','compact'))
    for i in range(1,4):
        dst=a.out/f'attempt_{i:03}'
        if not (dst/'comparison.json').is_file():
            if dst.exists():continue
            while True:
                try:
                    for service in a.services:resolve_service(service)
                    break
                except (RuntimeError,OSError):time.sleep(30)
            cmd=[sys.executable,'-u',str(a.probe),str(a.runner),str(dst),str(a.lock),'6imZUJGRUq4','36468',
                 '--gpu','3','--cap','56','--modes','compact_passive','--wait-for-lock','--services',*map(str,a.services)]
            env=dict(os.environ,CH4_PAIRED_TRACE='1',CH4_RENDER_PHYSICAL_GPU='2',CH4_NATIVE_VOXEL_MEMORY='0',
                     OPENAI_API_KEY='local',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
            env.pop('CH4_INITIAL_FORK',None)
            with (a.out/f'launch_{i:03}_{time.time_ns()}.log').open('xb') as f:
                result=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
            if result.returncode:continue
        summary=evaluate(native,compact,dst/'compact_passive')
        summary.update(plan_sha=file_hash(plan_file),prior_sha=file_hash(a.canonical_gate))
        atomic_json(report,summary)
        return
    raise RuntimeError('All passive launches failed; check original logs')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ['canonical_gate','runner','probe','lock','out']:p.add_argument(field,type=Path)
    p.add_argument('--services',type=Path,nargs='+',required=True)
    run(p.parse_args())
