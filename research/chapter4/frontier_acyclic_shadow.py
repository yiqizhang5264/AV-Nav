"""Record original full-precision cycle checks and a value-equality shadow. Only native decisions are returned."""
import base64
import hashlib
import importlib
import json
from pathlib import Path
import sys

import numpy as np


def unpack_array(x):
    a=np.asarray(x)
    if a.dtype.kind not in 'fiu':raise TypeError(a.dtype)
    return dict(shape=list(a.shape),dtype=a.dtype.str,bytes_b64=base64.b64encode(a.tobytes()).decode())


def tuple_record(position,action,other):
    return dict(position=unpack_array(position),action=unpack_array(action),other=[unpack_array(x) for x in other])


class ExactHistory:
    def __init__(self,state):
        self.state=state
        self.bins={}

    def find(self,position,action,other):
        key=hash(self.state(position,action,other))
        matches=[]
        for t,old_position,old_action,old_other in self.bins.get(key,()):
            if (np.array_equal(position,old_position) and np.array_equal(action,old_action) and
                    len(other)==len(old_other) and all(np.array_equal(a,b) for a,b in zip(other,old_other))):
                matches.append(t)
        return matches

    def add(self,t,position,action,other):
        # The native set stores its insertion hash and references to the original values.
        key=hash(self.state(position,action,other))
        self.bins.setdefault(key,[]).append((t,position,action,other))


def install(dst):
    cyc=importlib.import_module('vlfm.policy.utils.acyclic_enforcer')
    itm=importlib.import_module('vlfm.policy.itm_policy')
    for mod,h in [(cyc,'905c4cd56bec9d021f2be688018d1e0c2bda6cb1e87aff97a634f729fe305278'),
                  (itm,'4f12ea61bd85ddc61bbf083a7a930c7d3f911f6177667a2074e1489cc52ac605')]:
        if hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()!=h:raise ValueError(mod.__name__)
    cls=cyc.AcyclicEnforcer
    previous_check=cls.check_cyclic
    previous_add=cls.add_state_action
    caller_code=itm.BaseITMPolicy._get_max_information_gain.__code__
    history=ExactHistory(cyc.StateAction)
    current_checks={}
    stream=(dst/'exact_cycles.jsonl').open('x',buffering=1)
    def save(row):stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    def check(self,position,action,other=None):
        caller=sys._getframe(1)
        actual=previous_check(self,position,action,other)
        if caller.f_code is not caller_code:raise RuntimeError('Unexpected frontier caller')
        t=int(caller.f_locals['self']._num_steps)
        matches=history.find(position,action,other)
        current_checks.setdefault(t,[]).append(bool(actual))
        save(dict(t=t,operation='check',native_result=bool(actual),shadow_matches=matches,**tuple_record(position,action,other)))
        return actual
    def add(self,position,action,other=None):
        caller=sys._getframe(1)
        if caller.f_code is not caller_code:raise RuntimeError('Unexpected frontier caller')
        values=caller.f_locals; t=int(values['self']._num_steps)
        attempted=current_checks.pop(t,[])
        ordered=values['sorted_pts'];original=values['frontiers'];chosen=int(values['best_frontier_idx'])
        if not np.array_equal(ordered[chosen],action):raise ValueError('Native selection identity differs')
        same=[history.find(position,pt,other) for pt in ordered]
        if attempted:
            repaired=next((i for i,hits in enumerate(same) if not hits),None)
            if repaired is None:
                # Preserve the exact native all-cyclic fallback arithmetic and index basis.
                repaired=max(range(len(original)),key=lambda i:np.linalg.norm(original[i]-position))
            route_choice=int(repaired)
        else:
            route_choice=chosen  # The top-two retention branch bypassed the checker entirely.
        value=previous_add(self,position,action,other)
        save(dict(t=t,operation='add',original_index=chosen,shadow_index_given_same_predecision_state=route_choice,
                  different_next_goal=not np.array_equal(ordered[chosen],ordered[route_choice]),
                  original_checks=attempted,all_candidate_prior_exact= same,ordered_candidates=unpack_array(ordered),
                  ordered_values=unpack_array(values['sorted_values']),original_candidates=unpack_array(original),
                  **tuple_record(position,action,other)))
        history.add(t,position,action,other)
        return value
    cls.check_cyclic=check
    cls.add_state_action=add
    def close():
        stream.close()
        cls.check_cyclic=previous_check
        cls.add_state_action=previous_add
        if current_checks:raise ValueError('Dangling frontier query at process exit')
    return close
