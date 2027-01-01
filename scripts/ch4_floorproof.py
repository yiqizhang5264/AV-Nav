"""Floor-local navigation eligibility for confirmed native observations.

A semantic receipt cannot move with a cloud between floor maps. The detector
uses camera height above the agent, whereas the depth-view bank is relative to
the first observation on this map. Only measured input heights are used here.
"""
from dataclasses import dataclass
from functools import wraps
from typing import Optional

import numpy as np
from scipy.spatial import cKDTree

import ch4_relink as parent
from ch4_relink import conflict, revoke


@dataclass
class Batch:
    step: int
    xyz: np.ndarray
    base: float
    # A reuse can extend an observed surface, but cannot issue a new vote.
    # Handback surfaces have independent provenance and neither field set.
    issued_id: Optional[int] = None
    reuse_id: Optional[int] = None
    index: Optional[int] = None

    def below(self, height):
        # Do not discard a partially visible object on a step or a rising ramp.
        good = self.xyz[self.xyz[:,3] == 1,2]
        return bool(len(good) and np.all(np.isfinite(good)) and
                    self.base + good.max() < height - revoke.TAU)


def matching(rows, batches):
    if not batches or not len(rows):
        return np.zeros(len(rows),bool)
    points=np.vstack([b.xyz[:,:3] for b in batches])
    tree=cKDTree(points)
    return tree.query(rows[:,:3])[0] < 1.e-7


def retired_rows(rows, batches, stale, live):
    # The normal native write is concatenation. Use exact ownership in that
    # case, even if a second independent detection has identical coordinates.
    if sum(len(b.xyz) for b in batches)==len(rows):
        remove=np.empty(len(rows),bool)
        start=0
        for batch in batches:
            end=start+len(batch.xyz)
            if not np.array_equal(rows[start:end],batch.xyz):
                break
            remove[start:end]=id(batch) in stale
            start=end
        else:
            return remove
    # A native crop can discard rows. Don't delete a sample that still has
    # independent measured support when we can no longer identify its copy.
    return matching(rows,[b for b in batches if id(b) in stale]) & ~matching(rows,live)


def height(p):
    return float(p._observations_cache['robot_height'])


class Binder(conflict.Binder):
    def __init__(self):
        super().__init__()
        self.floor=None
        self.rows=None
        self.parts=[]
        self.changes=[]
        self.floor_bans={}
        self.sequence=0
        self.checked_rows=None

    def expired(self,p,prior):
        """Retire geometry and unlicensed descendants before native lookup."""
        low=[b for b in self.parts if b.below(height(p))]
        lost={b.issued_id for b in low if b.issued_id is not None}
        reused={b.reuse_id for b in self.parts if b.reuse_id is not None}
        if reused:
            # Native filtering and handback replace arrays between writes. Use
            # the same retained-sample test as the detection-side permission.
            if prior is not self.checked_rows:
                self.sync(p)
                self.checked_rows=prior
            lost.update(reused.difference(a.serial for a in self.anchors))
        if lost:
            # An identical new sample cannot keep an expired issuer alive.
            self.anchors[:]=[a for a in self.anchors if a.serial not in lost]
        low_rows={id(b) for b in low}
        stale=[b for b in self.parts if id(b) in low_rows or
               b.reuse_id in lost or b.issued_id in lost]
        return stale, lost, bool(low)

    def clear_goal(self,p,empty):
        revoke.invalidate(p)
        # The RNN's previous waypoint should not survive retirement of its goal.
        p._pointnav_policy.reset()
        p._last_goal=np.zeros(2)
        if empty:
            p.fist_detect=True
            p.double_detect=True

    def check(self,p,stage):
        floor=p._obstacle_map
        m=p._object_map
        category=p._target_object
        if self.rows is not m.clouds:
            self.rows=m.clouds
            self.parts=[]
            self.checked_rows=None
        if self.floor is None:
            self.floor=floor
        prior=m.clouds.get(category)
        old=m.last_target_coord
        moved=self.floor is not floor
        stale,lost,low=([],set(),False) if moved else self.expired(p,prior)
        if not moved and not stale:
            return
        count=len(prior) if prior is not None else 0
        if moved:
            # A numeric floor index can shift if a basement is inserted.
            self.floor_bans[id(self.floor)]=(self.floor,p.invalied_navigation_goal)
            p.invalied_navigation_goal=self.floor_bans.get(id(floor),(floor,[]))[1]
            self.floor=floor
            self.sequence+=1
            self.parts=[]
            self.checked_rows=None
            m.clouds.pop(category,None)
            reason='changed_map'
        else:
            reason='surface_below_floor' if low else 'issuer_expired'
            retire={id(b) for b in stale}
            batches=self.parts
            self.parts=[b for b in batches if id(b) not in retire]
            if count:
                # Handback can replace the array. Keep another current observation
                # even if it happens to have some coincident native samples.
                remove=(retired_rows(prior,batches,retire,self.parts) if lost else
                        matching(prior,stale) & ~matching(prior,self.parts))
                if not remove.any() and not lost:
                    return
                left=prior[~remove]
                if np.any(left[:,3]==1):
                    m.clouds[category]=left.copy()
                else:
                    m.clouds.pop(category,None)
        empty=not m.has_object(category)
        if moved:
            self.anchors.clear()
        self.sync(p)
        if count or old is not None or getattr(p,'_last_object_goal',None) is not None:
            self.clear_goal(p,empty)
        elif moved:
            p.fist_detect=p.double_detect=True
        if stage!='before_write':
            # Do not let the frame that straddled the map change vote a second time.
            if moved or empty:
                p._reconcile_records=[]
                p._binding_receipt=None
            elif getattr(p,'_binding_receipt',None):
                p._binding_receipt['live_ids']=[a.serial for a in self.anchors]
        self.changes.append(dict(stage=stage,reason=reason,epoch=self.sequence,
             height=height(p),before=count,kept=len(m.clouds.get(category,())),
             expired_steps=[b.step for b in stale],old_goal=old,
             expired_observations=[(b.step,b.index) for b in stale],
             lost_issuers=sorted(lost),
             expired_reuses=[(b.step,b.index,b.reuse_id) for b in stale if b.reuse_id in lost],
             old_floor_changed=moved,active_ids=[a.serial for a in self.anchors]))

    def begin(self,p):
        self.check(p,'before_write')
        super().begin(p)

    def write(self,p,name,*args):
        m=p._object_map
        if self.rows is not m.clouds:
            self.rows=m.clouds
            self.parts=[]
        n=len(m.clouds.get(name,()))
        super().write(p,name,*args)
        if self.current['result'] in ('committed','reused'):
            # Native z is relative to the camera-supporting ground at acquisition.
            row=self.current
            self.parts.append(Batch(int(p._num_steps),m.clouds[name][n:].copy(),height(p),
                                    row.get('id'),row['reuse_id'],row['index']))

    def end(self,p):
        self.check(p,'after_write')
        super().end(p)


class Controller(parent.Controller):
    def _drain(self,p):
        changes=self.bridge_binder.changes
        if not changes:
            return
        self._approach_trace=None
        self.candidate=self.offset_plan=None
        self._pending_reconciliation=None
        for row in changes:
            if hasattr(self,'bank'):
                if row['old_floor_changed'] or not row['kept']:
                    self.bank.clear()
                    if hasattr(self,'_past'):
                        self._past.clear()
                else:
                    expired=set(row['expired_observations'])
                    def retain(t,idx):
                        return (t,idx) not in expired and (t,None) not in expired
                    self.bank=type(self.bank)((e for e in self.bank if retain(e['t'],e['idx'])),
                                              maxlen=self.bank.maxlen)
                    if hasattr(self,'_past'):
                        self._past=type(self._past)((v for v in self._past if retain(v.t,v.index)),
                                                   maxlen=self._past.maxlen)
        self._floor_log=getattr(self,'_floor_log',[])+changes
        changes.clear()

    def _emit(self):
        for row in getattr(self,'_floor_log',[]):
            self.log('floor_evidence',**row)
        self._floor_log=[]

    def decide(self):
        self._emit()
        return super().decide()

    def step(self,p,obs):
        b=self.bridge_binder
        b.check(p,'after_geometry')
        self._drain(p)
        m,name=p._object_map,p._target_object
        before=m.clouds.get(name)
        action=super().step(p,obs)
        if action is None and m.has_object(name) and m.clouds[name] is not before:
            # A late correction can introduce measured points from the controller's
            # local frame. A filtered subset still has the original provenance.
            now=m.clouds[name]
            known=matching(now,b.parts)
            if not known.all():
                b.parts.append(Batch(self.t,now[~known].copy(),self.origin_z))
            b.check(p,'after_handback')
            self._drain(p)
            self._emit()
        return action


def install(dst):
    binder=Binder()
    class Isolated(Controller):
        bridge_binder=binder
    conflict.binding.install(dst,binder=binder,controller_type=Isolated)
    from vlfm.policy.base_objectnav_policy import BaseObjectNavPolicy as B
    old=B.act
    @wraps(old)
    def recorded(p,*args,**kw):
        out=old(p,*args,**kw)
        p._relink_action=int(out[0].item())
        return out
    B.act=recorded
