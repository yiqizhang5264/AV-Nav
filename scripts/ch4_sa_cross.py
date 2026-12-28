"""CPU-only replay of a paired frontier decision. No Habitat, GPU or remote calls.

The factor labels in each cell are [ordered SA input, Python RNG, acceptance
uniforms]; both callers' pre-selection memories are evaluated separately.
Only the deployed SHA-pinned source can be executed. Replay mismatches and
incompatible snapshots suppress the counterfactual interpretation.
"""
import argparse
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import random
import types

if __name__ == '__main__':
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
import numpy as np

PIN = 'de3c95763d47e489337032b8de31333ac09a733dfab9c4b00647aa7ce48f53a9'
ARMS = ('A', 'B')
REQUIRED = 'pts vals uniforms py dist path last chosen count stuck goal'.split()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


class Uniforms:
    """The actual CuPy draws, in call order, without advancing any RNG."""
    def __init__(self, draws):
        self.draws = draws
        self.n = 0

    def random(self, shape):
        check(self.n < len(self.draws), 'acceptance tape exhausted')
        row = self.draws[self.n]
        check(row.shape == tuple(shape), 'acceptance tape shape mismatch')
        self.n += 1
        return row


class Cpu:
    asnumpy = staticmethod(np.asarray)

    def __getattr__(self, key):
        return getattr(np, key)


def load_source(run):
    f = run/'workspace/vlfm/planner/SA_inte.py'
    raw = f.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == PIN, 'unexpected planner SHA256: '+str(f))
    # No change to the optimizer. Substitute only the CuPy backend.
    check(raw.count(b'import cupy as cp') == 1, 'unrecognized import')
    mod = types.ModuleType('offline_pinned_sa')
    mod.cp = Cpu()
    exec(compile(raw.replace(b'import cupy as cp', b''), str(f), 'exec'), mod.__dict__)
    mod.random = random.Random(0)
    return mod


def snapshot(run, step):
    f = run/'sa'/f'{step:04d}.npz'
    with np.load(f, allow_pickle=False) as z:
        missing = set(REQUIRED)-set(z.files)
        check(not missing, 'missing arrays '+str(sorted(missing))+' in '+str(f))
        s = {k:z[k] for k in REQUIRED+['cost','order','best_components'] if k in z}
        if 't' in z:
            check(int(z['t'].item())==step,'mismatched trace time')
    check(not any(f.parent.glob(f.stem+'_*.npz')), 'multiple planner calls for this step')
    n = len(s['pts'])
    check(n >= 2 and s['pts'].shape == (n,2) and s['vals'].shape == (n,), 'bad XY/gain shape')
    check(s['dist'].shape == (n,n) and s['path'].shape == (n,), 'bad matrix/path shape')
    check(s['path'][0] == 0 and sorted(s['path'].tolist()) == list(range(n)), 'invalid route')
    check(len(set(map(tuple, s['pts'][1:]))) == n-1, 'duplicate frontier XY')
    check(s['last'].shape == s['chosen'].shape == (2,) and s['goal'].size >= 2, 'bad selection memory')
    check(s['py'].shape == (625,) and s['uniforms'].shape == (20,400), 'bad RNG state or tape')
    check(all(np.isfinite(a).all() for a in s.values()), 'nonfinite capture')
    check(s['vals'].max() > 0 and s['vals'][0] == 0, 'undefined gain normalization')
    check(s['uniforms'].min() >= 0 and s['uniforms'].max() <= 1, 'invalid uniform draws')
    for k in ('count','stuck'):
        s[k] = int(s[k].item())
    s['py'] = s['py'].astype(np.uint64)
    s['file'] = str(f)
    s['sha256'] = hashlib.sha256(f.read_bytes()).hexdigest()
    return s


def choose(points, path, state):
    """itm_policy.py:465-518. Rank is 1-based after removing the robot.

    In this deployment StateAction has __hash__ but no value equality; a fresh
    instance is never found in the set. Check this fallback against the trace.
    """
    order = points[np.asarray(path[1:],dtype=int)]
    last, goal = state['last'], state['goal']
    which = None
    if not np.array_equal(last, np.zeros(2)):
        d = np.linalg.norm(order-last,axis=1)
        if d.min() <= .5:
            which = int(d.argmin())
    count, stuck = state['count'], state['stuck']
    keep = False
    reason = 'missing' if which is None else 'below_top2'
    if which is not None and which < 2:
        pt = order[which]
        if stuck <= 50 and np.linalg.norm(pt-points[0]) < 1.5 and np.array_equal(pt,goal):
            stuck += 1
        if count <= 120:
            count += 1
        keep = count < 80 and stuck < 25
        reason = 'retained' if keep else 'counter_limit'
    chosen = order[which if keep else 0]
    return dict(xy=chosen.tolist(), reason=reason, previous_rank=None if which is None else which+1)


def cost(dist, route):
    n = len(route)
    return math.fsum(float(dist[a,b])*(n-j-1)*.95**j for j,(a,b) in enumerate(zip(route,route[1:])))


def optimum(dist, points, limit=15):
    """Exact open path DP. Distinguish a second route from a different first stop."""
    m = len(points)-1
    if m > limit:
        return dict(status='skipped', reason='DP frontier limit', limit=limit)
    full = (1 << m)-1

    def choices(i, remaining):
        b = remaining
        n = bin(remaining).count('1')
        weight = n * .95**(m-n)
        while b:
            bit = b & -b
            j = bit.bit_length()
            yield weight*float(dist[i,j])+best(j,remaining ^ bit)[0], j
            b ^= bit

    @functools.lru_cache(None)
    def best(i, remaining):
        return min(choices(i,remaining)) if remaining else (0.,0)

    starts = sorted(choices(0,full))
    path, pending, prefix = [0], full, 0.
    second = math.inf
    while pending:
        ranked = sorted(choices(path[-1],pending))
        if len(ranked)>1:
            second = min(second, prefix+ranked[1][0])
        _, j = ranked[0]
        k = len(path)-1
        prefix += (m-k)*.95**k*float(dist[path[-1],j])
        path.append(j)
        pending ^= 1 << (j-1)
    best.cache_clear()
    v = starts[0][0]
    return dict(status='exact',cost=v,path=path,
                first_xy=points[path[1]].tolist(),
                second_route_gap=None if math.isinf(second) else max(0.,second-v),
                second_first_gap=starts[1][0]-v if m>1 else None,
                by_first=[dict(xy=points[j].tolist(),cost=c,gap=c-v) for c,j in starts])


def replay(mod, dist, state, tape):
    # Constructor makes throw-away paths. Restore Python state immediately
    # before the same reset() that SA.infer calls on the observed cost matrix.
    solver = mod.SA_ALGORITHM(mod.SA_ENV(dist), iter=400, T0=10, Tf=5.5, alpha=.97, gamma=.95)
    mod.random.setstate((3,tuple(map(int,state)),None))
    mod.cp.random = Uniforms(tape)
    solver.reset()
    f, path = solver.run()
    check(mod.cp.random.n == len(tape), 'unused acceptance draws')
    route = [int(i) for i in path]
    check(math.isclose(cost(dist,route),float(f),rel_tol=1e-10,abs_tol=1e-10), 'cost mismatch')
    return route


def prefixes(run):
    f = run/'prefix.jsonl'
    if not f.exists():
        return []
    records = [json.loads(l) for l in f.read_bytes().splitlines() if l.strip()]
    check([r['t'] for r in records] == list(range(len(records))), 'non-contiguous trace')
    return records


def step_info(a,b,step):
    x,y = prefixes(a),prefixes(b)
    diff = next((l['t'] for l,r in zip(x,y) if l['action']!=r['action']),None)
    if step is None:
        step = diff
        if step is None:
            common = set(f.name for f in (a/'sa').glob('*.npz')) & set(f.name for f in (b/'sa').glob('*.npz'))
            check(len(common)==1,'no first action divergence or unique common snapshot; specify --step')
            step = int(Path(next(iter(common))).stem)
    check(step>=0,'negative step')
    history = None
    if min(len(x),len(y))>step:
        history = dict(actions_equal_before=diff is None or diff>=step,
                       observations_equal_through=all(l['pre']==r['pre'] for l,r in zip(x[:step+1],y[:step+1]))
                       if all('pre' in r for r in x[:step+1]+y[:step+1]) else None,
                       actions_at_step=[x[step]['action'],y[step]['action']])
    return dict(step=step,first_action_difference=diff,prefix=history)


def compare(data, mod, sensitivity=0):
    check(0<=sensitivity<=256,'--sensitivity outside 0..256')
    a,b = [data[k] for k in ARMS]
    ia,ib = [{tuple(x):j for j,x in enumerate(s['pts'][1:],1)} for s in (a,b)]
    aligned = sorted(ia.keys() & ib.keys())
    same_start = np.array_equal(a['pts'][0],b['pts'][0])
    pre = {key:bool(np.array_equal(a[key],b[key])) for key in ('py','uniforms','pts','vals','last','count','stuck','goal')}
    pre.update(same_origin=same_start, same_frontier_set=ia.keys()==ib.keys(),
               same_gain_by_xy=ia.keys()==ib.keys() and all(a['vals'][ia[p]]==b['vals'][ib[p]] for p in aligned))
    out = dict(equal=pre, arms={}, cells={}, planner_sha=PIN)
    cache = {}

    def cell(i,j,k):
        s = data[i]
        key = (i, digest(data[j]['py']), digest(data[k]['uniforms']))
        if key not in cache:
            cache[key] = replay(mod,s['dist'],data[j]['py'],data[k]['uniforms'])
        route = cache[key]
        return dict(path=route,first_xy=s['pts'][route[1]].tolist(),
                    cost=cost(s['dist'],route),
                    selection={h:choose(s['pts'],route,data[h]) for h in ARMS})

    for arm,s in data.items():
        dist = mod.build_distance_matrix(s['pts'],s['vals'],ignore_rot=True)
        equal_dist = np.allclose(dist,s['dist'],rtol=1e-9,atol=1e-10)
        obs = cell(arm,arm,arm)
        out['cells'][arm*3] = obs
        opt = optimum(s['dist'],s['pts'])
        if opt['status']=='exact':
            opt['choice'] = choose(s['pts'],opt['path'],s)
            opt['observed_suboptimality'] = cost(s['dist'],s['path'])-opt['cost']
        checks = dict(cost_matrix=bool(equal_dist),
                      path=bool(np.array_equal(obs['path'],s['path'])),
                      chosen=bool(np.array_equal(obs['selection'][arm]['xy'],s['chosen'])))
        if 'cost' in s:
            checks['recorded_cost'] = math.isclose(float(s['cost'].item()),obs['cost'],rel_tol=1e-9,abs_tol=1e-10)
        if 'order' in s:
            checks['recorded_order'] = np.array_equal(s['pts'][obs['path']],s['order'])
        out['arms'][arm] = dict(file=s.get('file'),sha256=s.get('sha256'),checks=checks,
            max_abs_dist_error=float(np.max(abs(dist-s['dist']))),exact=opt,
            points=s['pts'].tolist(),gains=s['vals'].tolist(),
            components=s['best_components'].tolist() if 'best_components' in s else None,
            last=s['last'].tolist(),goal=s['goal'].tolist(),count=s['count'],stuck=s['stuck'],
            actual_path=s['path'].tolist(),actual_choice=s['chosen'].tolist(),
            py_sha=digest(s['py']),uniforms_sha=digest(s['uniforms']))
    if not all(all(x['checks'].values()) for x in out['arms'].values()):
        return dict(out,status='unverified',reason='replay mismatch; no crossed inference')
    if not (pre['same_origin'] and pre['same_frontier_set']):
        return dict(out,status='incompatible',reason='origin or physical frontier set differs',
                    only_a=np.asarray(sorted(ia.keys()-ib.keys())).tolist(),
                    only_b=np.asarray(sorted(ib.keys()-ia.keys())).tolist())
    # Each ordered input includes its scores, candidate ordering and exact cost matrix.
    out['cells'] = {i+j+k:cell(i,j,k) for i in ARMS for j in ARMS for k in ARMS}
    out['axes'] = ['ordered_input','python_state','cupy_uniforms']
    out['aligned_gains'] = [dict(xy=list(map(float,p)),a=float(a['vals'][ia[p]]),b=float(b['vals'][ib[p]]),
                                 delta=float(b['vals'][ib[p]])-float(a['vals'][ia[p]])) for p in aligned]
    changed = {}
    for z,factor in enumerate(out['axes']):
        # Compare one intervention at a time and hold the caller's memory fixed.
        changes = []
        for k,lhs in out['cells'].items():
            if k[z]!='A':
                continue
            key = k[:z]+'B'+k[z+1:]
            rhs = out['cells'][key]
            if lhs['first_xy']!=rhs['first_xy'] or any(lhs['selection'][m]['xy']!=rhs['selection'][m]['xy'] for m in ARMS):
                changes.append(dict(pair=[k,key],raw_first_changed=lhs['first_xy']!=rhs['first_xy'],
                     choice_changed=[m for m in ARMS if lhs['selection'][m]['xy']!=rhs['selection'][m]['xy']]))
        changed[factor] = changes
    out['one_axis_switches'] = changed
    if sensitivity:
        # Synthetic streams for a sensitivity check, not live CuPy seeds or trajectories.
        from collections import Counter
        results = {}
        for arm,s in data.items():
            choices = Counter()
            for seed in range(sensitivity):
                py = random.Random(seed).getstate()[1]
                uniforms = np.random.default_rng(seed).random((20,400))
                route = replay(mod,s['dist'],py,uniforms)
                choices[tuple(choose(s['pts'],route,s)['xy'])] += 1
            results[arm] = [dict(xy=list(p),count=n) for p,n in sorted(choices.items())]
        out['synthetic_python_numpy_draws'] = dict(n=sensitivity,by_arm=results)
    return dict(out,status='verified')


def analyze(a,b,step=None,sensitivity=0):
    result = dict(a=str(a), b=str(b))
    try:
        result.update(step_info(a,b,step))
        data = {lab:snapshot(run,result['step']) for lab,run in zip(ARMS,(a,b))}
        mod = load_source(a)
        load_source(b)
        result.update(compare(data,mod,sensitivity))
    except Exception as exc:
        result.update(status='missing' if isinstance(exc, FileNotFoundError) else 'invalid',
                      error=type(exc).__name__+': '+str(exc))
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('a',type=Path)
    p.add_argument('b',type=Path)
    p.add_argument('--step',type=int)
    p.add_argument('--sensitivity',type=int,default=0)
    args = p.parse_args()
    result = analyze(args.a,args.b,args.step,args.sensitivity)
    print(json.dumps(result,allow_nan=False,indent=2))
    raise SystemExit(0 if result['status']=='verified' else 2)
