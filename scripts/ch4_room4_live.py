"""Process-local frontier adapter for the matched 2x2 navigation runs."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import textwrap
import time

import numpy as np

import ch4_room4_core as core

PIN = '4f12ea61bd85ddc61bbf083a7a930c7d3f911f6177667a2074e1489cc52ac605'
SEED = 100


def room_state(policy, z):
    """Read current sparse semantic keys, without re-encoding RGB or storing a second map."""
    import torch
    from open3d import core as o3c
    state = policy.slam.point_state
    attrs = policy._objects_attributes_dict[policy._target_object]
    labels, extra, prior = core.vocabulary(policy.room_candidate, attrs['attributes'][0],
                                            attrs['probability'][0])
    def host(x):
        return x.detach().float().cpu().numpy()
    text = host(policy.room_embedding)
    if extra:
        text = np.vstack([text, host(policy.attributes_embeddings)[extra]])
    voxel = float(state.voxel_size)
    if state.block_resolution != 1 or len(text) != len(labels):
        raise ValueError('unexpected voxel or text layout')
    dl = torch.utils.dlpack
    indices = dl.from_dlpack(state.active_buf_indices().to_dlpack()).to(state.emb_keys.device)
    keys = state.emb_keys[indices]
    has = (keys != 0).any(dim=1)
    if not bool(has.any()):
        return labels, prior, voxel, np.empty((0, 2)), np.empty((0, len(labels)))
    sel = o3c.Tensor.from_dlpack(dl.to_dlpack(indices[has].contiguous())).cuda()
    xyz = host(dl.from_dlpack(state.buf_coords(sel).to_dlpack()))
    valid = ((xyz[:, 2] > z+core.CONFIG['bottom']) &
             (xyz[:, 2] < z+core.CONFIG['top']))
    keys = keys[has].cpu().numpy()[valid]
    xy, probs = core.columns(xyz[valid], keys, state.embedding_book.detach().numpy(), text, voxel)
    return labels, prior, voxel, xy, probs


class Trial:
    def __init__(self, arm, path):
        if arm not in ('A','B','C','D'):
            raise ValueError(arm)
        self.arm, self.path = arm, path
        self.room = arm in ('B','D')
        self.hold = arm in ('C','D')
        self.lock = core.Commitment()
        self.py_rng = random.Random(SEED).getstate()
        self.cu_rng = None
        self.count = 0

    def log(self, event, **fields):
        row = dict(event=event, arm=self.arm, **fields)
        with self.path.open('x' if event == 'install' else 'a') as fp:
            fp.write(json.dumps(row, separators=(',',':'), allow_nan=False)+'\n')

    def rank(self, p, pts, values, gains):
        t = int(p._num_steps)
        cache = p._observations_cache
        z = float(cache['robot_height'])
        start = time.monotonic()
        labels, prior, voxel, cols, probs = room_state(p, z)
        candidates = []
        for pt, val in zip(pts,values):
            g = gains[tuple(pt)]
            yaw = float(g[3])
            region = core.region(pt, yaw, p._obstacle_map, cols, probs, prior, voxel)
            adjusted = float(val) * (1. + region['relevance'])
            candidates.append(dict(xy=pt.tolist(), yaw=yaw, raw=float(val), adjusted=adjusted,
                                   explore=float(g[1]), semantic=float(g[2]), **region))
        self.record = dict(t=t, xy=cache['robot_xy'].tolist(), z=z, floor=int(p._cur_floor_index),
                           target=p._target_object, labels=labels, prior=prior.tolist(),
                           columns=len(cols), candidates=candidates, call=self.count,
                           room_s=time.monotonic()-start)
        # Keep native candidate indexing to expose all arms to the same SA draws
        # on an identical state. No alteration of the annealer or its costs.
        if not self.room:
            return values
        return np.asarray([q['adjusted'] for q in candidates], dtype=values.dtype)

    def infer(self, solver, pts, values):
        # Upstream uses both Python and CuPy. Habitat's seed does not seed
        # CuPy. Run these two streams privately, seeded once per natural run.
        import cupy as cp
        py, cu = random.getstate(), cp.random.get_random_state()
        if self.cu_rng is None:
            self.cu_rng = cp.random.RandomState(SEED)
        try:
            random.setstate(self.py_rng)
            cp.random.set_random_state(self.cu_rng)
            out = solver.infer(pts, values)
            self.py_rng = random.getstate()
            self.count += 1
            return out
        finally:
            random.setstate(py)
            cp.random.set_random_state(cu)

    def choose(self, p, pts, vals, preferred, top):
        j, reason = preferred, 'disabled'
        ego = p._observations_cache['robot_xy']
        if self.hold:
            j, reason = self.lock.choose(int(p._num_steps), p._obstacle_map, ego, pts,
                    preferred, p.infeasible_frontiers,
                    lambda pt:p._acyclic_enforcer.check_cyclic(ego,pt,top))
        self.log('frontier', **self.record, sa=pts.tolist(), scores=vals.tolist(),
                 native=pts[preferred].tolist(), selected=pts[j].tolist(),
                 held=bool(j != preferred), reason=reason,
                 age=self.record['t']-self.lock.start if self.hold else None,
                 anchor=self.lock.anchor.tolist() if self.hold else None,
                 native_info=os.getenv('DEBUG_INFO',''))
        return j


def attach(policy_class, trial):
    method = policy_class._get_max_information_gain
    source = textwrap.dedent(inspect.getsource(method))
    changes = [
        ('    top_two_values = tuple(sorted_values[:2])',
         '    sorted_values = _trial.rank(self, sorted_pts, sorted_values, gain_dict)\n'
         '    top_two_values = tuple(sorted(sorted_values,reverse=True)[:2])'),
        ('    path_result = self.path_planner.infer(sorted_pts_current, sorted_values_current)',
         '    path_result = _trial.infer(self.path_planner, sorted_pts_current, sorted_values_current)'),
        ('    best_frontier = sorted_pts[best_frontier_idx]',
         '    best_frontier_idx = _trial.choose(self, sorted_pts, sorted_values, best_frontier_idx, top_two_values)\n'
         '    best_frontier = sorted_pts[best_frontier_idx]')]
    for anchor, replacement in changes:
        if source.count(anchor) != 1:
            raise RuntimeError('planner source changed at '+anchor)
        source = source.replace(anchor, replacement)
    ns = dict(method.__globals__, _trial=trial)
    exec(compile(source, '<isolated-room-factorial>', 'exec'), ns)
    policy_class._get_max_information_gain = ns['_get_max_information_gain']
    return hashlib.sha256(source.encode()).hexdigest()


def install(dst):
    from vlfm.policy import itm_policy
    from ch4_opportunity_live import install_name
    if hashlib.sha256(Path(itm_policy.__file__).read_bytes()).hexdigest() != PIN:
        raise RuntimeError('unverified upstream policy')
    install_name(dst)
    trial = Trial(os.environ['CH4_ROOM4_ARM'], Path(os.environ['CH4_ROOM4_TRACE']))
    digest = attach(itm_policy.BaseITMPolicy, trial)
    trial.log('install', config=core.CONFIG, sa_seed=SEED, room=trial.room, hold=trial.hold,
              base_sha256=PIN, method_sha256=digest)
