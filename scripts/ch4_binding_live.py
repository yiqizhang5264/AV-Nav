"""Native semantic permission belongs to a committed RGB-D surface.

Wrap only the two detection paths of the pinned deployment. Inference, depth
extraction, multi-view judgement, action logic and STOP stay in the parent.
No additional point sampling and no simulator labels.
"""
from dataclasses import dataclass
import hashlib
import inspect
from pathlib import Path
import textwrap
import numpy as np
from scipy.spatial import cKDTree

import ch4_revoke_live as revoke
from ch4_evidence import compress

POLICY_SHA = 'c2e2e89429adff7d9dff88646612b09a66606cde574fae798d9b31e24f3d7a0d'
MAP_SHA = '28640b5c2193419cba994608d833a1f5e11d120c42642dd45d89edcf92e81066'
MIN = revoke.MIN
TAU = revoke.TAU


@dataclass(eq=False)
class Anchor:
    serial: int
    t: int
    points: np.ndarray


def measured(rows):
    """Only points within the native reliable depth range can carry a vote."""
    return compress(rows[rows[:,3]==1,:3])


def unique_match(xyz, anchors):
    """Require one dominant surface, no plausible runner-up, in both directions."""
    x = compress(xyz[:,:3])
    if len(x)<MIN or not anchors:
        return None, []
    tree = cKDTree(x)
    scores,possible,strong = [],[],[]
    for a in anchors:
        n = int(revoke.near(x, cKDTree(a.points)).sum())
        m = int(revoke.near(a.points, tree).sum())
        forward,reverse = n/len(x),m/len(a.points)
        scores.append(dict(id=a.serial,current=n,anchor=m,coverage=[forward,reverse]))
        if min(n,m)>=6 and max(forward,reverse)>=.05:
            possible.append(a)
        if min(n,m)>=MIN and forward>.5 and reverse>=.05:
            strong.append(a)
    return (strong[0] if len(strong)==len(possible)==1 else None),scores


class Binder:
    """One tracker for a single policy. A native reset invalidates its keys."""
    def __init__(self):
        self.key = None
        self.anchors = []
        self.serial = 0

    def sync(self,p):
        m = p._object_map
        key = (id(p._obstacle_map),p._target_object,id(m),id(m.clouds))
        if key!=self.key or self.owner is not m.clouds:
            self.key, self.owner = key, m.clouds
            self.anchors.clear()
        if not m.has_object(p._target_object):
            self.anchors.clear()
        elif self.anchors:
            # Exact retained samples only; do not transfer support through
            # a nearby point left behind by a screen or by update_explored.
            live = m.clouds[p._target_object]
            live = live[(live[:,3]==1)&np.isfinite(live[:,:3]).all(axis=1),:3]
            tree = cKDTree(live)
            for a in self.anchors:
                a.points = a.points[tree.query(a.points)[0]<1.e-7]
            self.anchors[:] = [a for a in self.anchors if len(a.points)>=MIN]

    def begin(self,p):
        self.sync(p)
        self.before = bool(p.fist_detect)
        self.logs = []
        self.votes = []
        self.current = None

    def ask(self,p,idx,cloud,force=False):
        # Native pre-check already sampled this detection. Never consume a
        # second RNG draw to decide whether a semantic request is needed.
        self.sync(p)
        anchor,scores = (None,[]) if force or cloud is None or p.fist_detect else unique_match(cloud,self.anchors)
        self.anchor = anchor
        self.current = dict(index=int(idx),asked=anchor is None,scores=scores,
                            reuse_id=None if anchor is None else anchor.serial,
                            result='unconfirmed',appended=0)
        self.logs.append(self.current)
        return anchor is None

    def yes(self,p):
        # The outer ch4_reconcile recorder has already recorded this exact
        # annotated mask. A provisional yes alone cannot unlock any other box.
        key,vote = p._reconcile_records[-1]
        if vote!='yes':
            raise ValueError('unbound VQA verdict')
        self.current.update(result='positive_not_written',mask_digest=key)

    def write(self,p,name,*args):
        self.sync(p)  # the colour-choice branch can reset immediately before write
        m=p._object_map
        old=m.clouds.get(name)
        n=0 if old is None else len(old)
        m.update_map(name,*args)
        row=self.current
        if not m.has_object(name) or len(m.clouds[name])<=n:
            row['result']='no_append'
            return
        new=m.clouds[name][n:]
        xyz=measured(new)
        row.update(appended=len(new),cells=len(xyz))
        if self.anchor is None:
            if 'mask_digest' not in row:
                raise ValueError('missing affirmative mask')
            valid=len(xyz)>=MIN
        else:
            # The actual native write can use a different random subsample
            # than the pre-check. Reject any unverified change of identity.
            actual,_=unique_match(new[new[:,3]==1],self.anchors)
            valid=actual is self.anchor
        if not valid:
            if old is None:
                del m.clouds[name]
            else:
                m.clouds[name]=old
            row['result']='unsupported_append'
            return
        if self.anchor is None:
            self.serial+=1
            anchor=Anchor(self.serial,int(p._num_steps),xyz)
            self.anchors.append(anchor)
            self.votes.append((row['mask_digest'],anchor))
            row.update(result='committed',id=anchor.serial)
        else:
            row['result']='reused'
        p.fist_detect=False

    def end(self,p):
        self.sync(p)
        # Keep no stale yes in the handback/restore bank. Negative responses
        # remain available to the original reconciliation logic.
        allowed={digest for digest,a in self.votes if a in self.anchors}
        raw=p._reconcile_records
        p._reconcile_records=[(k,v) for k,v in raw if v!='yes' or k in allowed]
        p.fist_detect=not bool(self.anchors)
        p._binding_receipt=dict(queries=self.logs,first_before=self.before,
            first_after=bool(p.fist_detect),live_ids=[a.serial for a in self.anchors],
            dropped_yes=len(raw)-len(p._reconcile_records))


def adapt(source):
    """Require the two exact native call sites. Work on a private function copy."""
    def sub(old,new,count=1):
        nonlocal source
        if source.count(old)!=count:
            raise RuntimeError('native binding site changed: '+old)
        source=source.replace(old,new)
    sub('if (self._use_vqa and self.fist_detect) or (not same_detected_object):',
        'if _binding.ask(self,idx,global_cloud if self._object_map.has_object(self._target_object) else None,not same_detected_object):')
    sub('if self._use_vqa and self.fist_detect:', 'if _binding.ask(self,idx,None,True):')
    sub('self.fist_detect = False','_binding.yes(self)',2)
    sub('self._object_map.update_map(', '_binding.write(self,',2)
    return source


def build(fn, binder=None):
    if binder is None:
        binder=Binder()
    ns=dict(fn.__globals__,_binding=binder)
    src=adapt(textwrap.dedent(inspect.getsource(fn)))
    exec(compile('from __future__ import annotations\n'+src,'<ch4_instance_binding>','exec'), ns)
    transformed=ns[fn.__name__]
    def update(p,*args,**kwargs):
        if not p._use_vqa:
            return fn(p,*args,**kwargs)
        binder.begin(p)
        result=transformed(p,*args,**kwargs)
        binder.end(p)
        return result
    return update


class Controller(revoke.Controller):
    def decide(self):
        receipt=getattr(self.policy,'_binding_receipt',None)
        if receipt and (receipt['queries'] or receipt['first_before']!=receipt['first_after']):
            self.log('native_binding',**receipt)
        self.policy._binding_receipt=None
        return super().decide()


def install(dst, *, binder=None, controller_type=Controller):
    from vlfm.policy.base_objectnav_policy import BaseObjectNavPolicy as B
    from vlfm.mapping import object_point_cloud_map
    for file,sha in [(inspect.getsourcefile(B._update_object_map),POLICY_SHA),
                     (object_point_cloud_map.__file__,MAP_SHA)]:
        if hashlib.sha256(Path(file).read_bytes()).hexdigest()!=sha:
            raise RuntimeError('unverified runtime '+str(file))
    B._update_object_map=build(B._update_object_map, binder)
    revoke.reconcile.install(dst,use_latest=True,controller_type=controller_type)
