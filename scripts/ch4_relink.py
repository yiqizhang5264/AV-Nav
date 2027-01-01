"""Opt-in delayed geometry for a live semantic receipt and bounded stall recovery.

No evaluator, semantic annotations, action replay or per-scene constants.
"""
import math
from copy import copy
from dataclasses import dataclass
from functools import wraps

import numpy as np

import ch4_native_joint as base
import ch4_relink_stand as stand
import ch4_sector_live as live
from ch4_native_joint import guard, conflict, ev, rec, revoke, route


@dataclass(frozen=True)
class Pending:
    owner: tuple
    serial: int
    digest: str
    anchor: ev.TriggerView
    points: np.ndarray

    def valid(self, owner, receipt, t):
        return (owner == self.owner and 0 <= t-self.anchor.t <= 96 and
                receipt is not None and receipt['live_ids'] == [self.serial])


def link(anchor, view, cloud):
    """Use precisely the parent association tests. Distinguish a quantized
    nominal step from a stationary re-detection even near a navmesh boundary."""
    shared, info = base.paired_surface(anchor, view, cloud)
    if info.get('reason') != 'no_new_pose' or info['distance_m'] < .25-route.CELL/2:
        return shared, info
    # Within half a map cell of nominal translation. Use the actual camera
    # poses for both projections, never round the displacement in the geometry.
    info.update(quantized_step=True)
    views = {'H':anchor.view, 'A':view}
    stats, pairs = {}, {}
    for key,i,j in [('H__A','H','A'),('A__H','A','H')]:
        stats[key],pairs[key] = ev.spatial.direction(views[i],views[j])
    info.update(details=stats, tau_m=.08, reason='incomplete_bidirectional_support')
    if any(s['status'] != 'pass' for s in stats.values()):
        if any(s['status']=='conflict' for s in stats.values()):
            info['status']='conflict'
        return None, info
    info['image_support'] = ev.image_support(view['mask'],pairs)
    info['prior'] = ev.support(cloud,view)
    if not info['image_support']['passed'] or info['prior']['status']!='linked':
        return None, info
    info['edges'] = {'H__A':'pass'}
    pts = base.assoc.shared_cloud(views,info,pairs)
    if not np.isfinite(pts).all() or len(ev.compress(pts))<revoke.MIN:
        return None, info
    info.pop('reason')
    info['status']='linked'
    return pts, info


def single(cloud, views):
    scores = [ev.support(cloud,v) for v in views]
    strong = [i for i,s in enumerate(scores) if s['status']=='linked']
    if (len(strong)!=1 or any(not s.get('current') for s in scores)
            or any(s['possible'] for i,s in enumerate(scores) if i not in strong)):
        return None,scores
    return strong[0],scores


def owner(c):
    p=c.policy
    return id(c.floor),id(p._object_map),id(p._object_map.clouds),p._target_object


def available(c):
    p=c.policy
    return (p._done_initializing and p._climb_stair_over and not p._obstacle_map._look_for_downstair_flag
            and c.t<499 and c._pending_reconciliation is None and
            p._object_map.has_object(p._target_object) and route.inside(route.cell(c.xy)))


def collecting(c):
    """A stationary native initialization scan can supply an observation.

    Never grant control during initialization. A floor/map change or loss of
    the committed instance still ends this evidence lifetime.
    """
    p=c.policy
    return (c.phase=='native' and not p._done_initializing and p._climb_stair_over
            and not p._obstacle_map._look_for_downstair_flag and c._pending_reconciliation is None
            and c.t<499 and p._object_map.has_object(p._target_object)
            and route.inside(route.cell(c.xy)))


class Controller(base.Controller):
    candidate = None
    offset_plan = None
    attempted = None
    after_stall = False
    dock_key = None

    def _take(self,standalone):
        if not standalone:
            return super()._take(False)
        write,row = self._write
        ok=super()._take(True)
        self.candidate = None
        if (not ok and (collecting(self) or (available(self) and self._approach_trace is not None))
                and write['index']==row['idx'] and
                rec.digest(rec.outline(self.rgb,self.boxes[row['idx']]['mask'])) == write['mask_digest']):
            anchor=ev.TriggerView('',id(self.floor),self.t,row['idx'],row['view'])
            points=ev.signal._reduced(rec.points(anchor.view))
            self.candidate=Pending(owner(self),write['id'],write['mask_digest'],anchor,points)
            self.log('relink_pending',serial=write['id'],source_t=self.t,points=len(points),
                     during_initialize=collecting(self))
        return ok

    def _binding(self, token):
        p=self.policy
        if not available(self) or self._approach_trace is None:
            return
        native=revoke.native_surface(token.anchor.view,p._camera_height)
        live_cloud=conflict.binding.measured(p._object_map.clouds[p._target_object])
        agree=conflict.overlap(native,live_cloud)
        if (not agree or conflict.book(p).matches(native) or
                any(conflict.overlap(native,r.tree.data) for r in self.ledger())):
            return
        goal=copy(p._object_map).get_best_object(p._target_object,self.xy)
        if (goal is None or not np.isfinite(goal[:2]).all() or guard._retirement(p,self.xy,goal[:2])
                or np.linalg.norm(native[:,:2]-goal[:2],axis=1).min()>revoke.TAU
                or any(math.dist(c,goal[:2])<.45 and self.t-t<20 for c,t in self.negative)):
            return
        return goal[:2],agree,live_cloud

    def _link_later(self, token, goal, binding, live_cloud):
        if self.t<=token.anchor.t or not self.boxes:
            return False
        views=[ev.observation(self.frames[-1],b,self.f) for b in self.boxes]
        idx,scores=single(token.points,views)
        detail=dict(serial=token.serial,source_t=token.anchor.t,scores=scores,current_idx=idx)
        if idx is None:
            self.log('relink_attempt',**detail,reason='no_unique_support')
            return False
        shared,stats=link(token.anchor,views[idx],token.points)
        self.log('relink_attempt',**detail,association=stats,matched=shared is not None)
        if shared is None:
            return False
        registered=ev.compress(shared)
        registered[:,2]+=self.policy._camera_height-self.frames[-1][0][2]
        if (not conflict.overlap(registered,live_cloud) or conflict.book(self.policy).matches(registered)
                or any(conflict.overlap(registered,r.tree.data) for r in self.ledger())):
            return False
        self.track='native-'+str(token.serial)
        self.round=0
        self.begin,self.available=self.t,min(96,499-self.t)
        self.g=base.measured_bounds(shared,views[idx]['pose'],self.f)
        self.points,self.shared=token.points,shared
        self.stalled=[]
        key=f"native/{token.serial}/{token.anchor.t}/{self.t}/{token.digest}"
        self.plan_doc=self.bridge=base.Certificate(key,token.serial,token.anchor.t,token.anchor.t,
                                                   id(self.floor),self.policy._target_object,True)
        self.accepted=(self.track,key,self.round)
        self.authorized=True
        self.preparing=self.relax=False
        self.queue=[]
        self.pending=self.cached=None
        self.free=np.ones((route.N,route.N),bool)
        self.log('native_joint_certificate',track=self.track,key=key,serial=token.serial,
                 source_t=token.anchor.t,idx=token.anchor.index,digest=token.digest,native_goal=goal,
                 standalone=True,history_points=len(token.points),tracked_points=len(token.points),
                 shared_points=len(shared),association=stats,binding=binding,delayed=True,
                 vote_t=token.anchor.t,current_idx=idx,live_ids=self.ids)
        return True

    def decide(self):
        p=self.policy
        receipt=getattr(p,'_binding_receipt',None)
        self.ids=receipt['live_ids'] if receipt else []
        current_owner=owner(self)
        last=getattr(self,'_last_pose',None)
        self._last_pose=(current_owner,self.xy.copy(),self.yaw)
        if last is None or last[0]!=current_owner:
            self.edges=[]
            self.candidate=self.offset_plan=self.attempted=None
            self.tried=set()
        self.after_stall=False
        if (last is not None and last[0]==current_owner and getattr(p,'_relink_action',None)==1
                and math.dist(self.xy,last[1])<.1):
            self.after_stall=True
            self.edges=(self.edges+[(last[1],last[2])])[-12:]
        if self.candidate and not self.candidate.valid(current_owner,receipt,self.t):
            self.candidate=self.offset_plan=None
        if self.phase!='native':
            self.candidate=None
        before=self.phase
        action=super().decide()
        if action is not None or self.phase!='native' or before!='native':
            return action
        token=self.candidate
        if token is None:
            return
        valid=(token.valid(owner(self),receipt,self.t) and
               not any(v['vote']=='no' and v['t']==self.t for v in self.bank))
        if valid and collecting(self):
            self.log('relink_held',serial=token.serial,source_t=token.anchor.t)
            return
        bound=self._binding(token) if valid else None
        if bound is None:
            self.log('relink_expired',serial=token.serial)
            self.candidate=self.offset_plan=None
            return
        goal,binding,live_cloud=bound
        if self._link_later(token,goal,binding,live_cloud):
            self.offset_plan=self.candidate=None
            return self.begin_dock()
        # A live native receipt may support a motion, never a joint STOP.
        d=math.dist(goal,self.xy)
        stall_stop=(self.after_stall and .6<d<1. and abs(d-p.min_distance_xy)<.1)
        if not stall_stop and self.offset_plan is None:
            return
        g=base.measured_bounds(token.points,token.anchor.view['pose'],self.f)
        return self._offset(token.serial,g,[token.points],499-self.t,stall_stop)

    def _grid(self,g):
        vol=live.local._Volume(g,self.xy,local_floor=self.local_floor)
        keys,trail=live.local._keys(self.frames,np.asarray(g['center']),g['height'])
        for i in keys:
            vol.integrate(*self.frames[i])
        proof={}
        grid,approved=vol.navigation(self.xy,trail,proof,regional=True)
        if self.phase=='dock':
            grid &= self.free
        return grid,approved,proof

    def _offset(self,serial,g,clouds,budget,should_try):
        """At most one measured step per receipt. Recheck every action."""
        plan=self.offset_plan
        if plan and plan['serial']!=serial:
            plan=self.offset_plan=None
        if budget<1 or abs(self.pitch)>1:
            self.offset_plan=None
            return
        if plan and plan['moving']:
            if self.phase=='dock':
                self.offset_plan=None
                return
            # Reorient a native approach at the actual position, giving the
            # next sensor input a chance to contribute independent evidence.
            if not self.after_stall and self.t<=plan['until']:
                face=live.heading(*(g['center']-self.xy))
                action=live.yaw_action(self.yaw,face)
                if action:
                    self.log('offset_face',action=action,serial=serial)
                    return action
            self.offset_plan=None
            return
        if not plan and (not should_try or serial in self.tried):
            return
        grid,approved,proof=self._grid(g)
        if not plan:
            self.tried.add(serial)
            choices=stand.options(grid,approved,self.xy,self.yaw,clouds,self.edges,budget)
            self.log('offset_search',serial=serial,proof=proof,choices=choices,
                     origin=self.xy,yaw=self.yaw,stalled=self.after_stall,
                     before=stand.score(self.xy,clouds),forbidden=len(self.edges))
            if not choices:
                return
            plan=self.offset_plan=dict(choices[0],serial=serial,moving=False,
                                      start=self.xy.copy(),until=self.t+min(budget,13))
        target=plan['end']
        if (self.t>=plan['until'] or math.dist(self.xy,plan['start'])>route.CELL/2 or
                not stand.safe(grid,approved,self.xy,target)):
            self.log('offset_veto',serial=serial,reason='stand_or_budget')
            self.offset_plan=None
            return
        action=live.yaw_action(self.yaw,plan['angle'])
        if action is None:
            end=self.xy+stand.unit(self.yaw)*.25
            if (not stand.safe(grid,approved,self.xy,end) or stand.blocked(self.edges,self.xy,self.yaw)
                    or not stand.body_clear(self.frames[-1],self.f,self.yaw)):
                self.log('offset_veto',serial=serial,reason='swept_body')
                self.offset_plan=None
                return
            action=1
            plan['moving']=True
        self.log('offset_action',serial=serial,action=action,goal=target,yaw=self.yaw)
        return action

    def stand_grid(self,vol,trail,proof):
        grid,approved=super().stand_grid(vol,trail,proof)
        if self.phase=='dock' and self.bridge and self.bridge.standalone:
            self._physical_grid=grid
            self._landings=approved
            mask,refused=stand.landing_grid(grid,approved,self.xy,self.yaw,self.edges)
            self.log('landing_filter',refused=refused)
            return grid & mask,approved
        return grid,approved

    def motor(self,goal,face,terminal):
        a=super().motor(goal,face,terminal)
        if a==1 and self.phase=='dock' and self.bridge and self.bridge.standalone:
            end=self.xy+.25*stand.unit(self.yaw)
            if (stand.blocked(self.edges,self.xy,self.yaw) or
                    not stand.safe(self.free,self._landings,self.xy,end)):
                self.log('landing_veto',end=end)
                return None
        return a

    def dock(self):
        self._physical_grid=None
        self._landings=None
        cert=self.bridge
        if not cert or not cert.standalone or not self.authorized:
            return super().dock()
        previous=self.free
        try:
            return self._approach()
        finally:
            if self._physical_grid is not None and self.bridge is cert and self.phase=='dock':
                self.free=previous & self._physical_grid

    def _approach(self):
        # On a delayed handoff, the two closest samples can both lie at a
        # foreground edge. Before stopping at the edge of the accepted band,
        # check whether a short safe move improves BOTH surface distributions.
        cert=self.bridge
        if not cert or not cert.standalone or not self.authorized:
            return super().dock()
        if not available(self) or self.ids!=[cert.serial]:
            return self.finish('receipt_expired')
        if self.accepted!=(self.track,self.plan_doc.key,self.round):
            return self.finish('no_joint_clearance')
        clouds=[self.points,self.shared]
        d=stand.score(self.xy,clouds)
        remaining=min(self.available-(self.t-self.begin),499-self.t)
        delayed=cert.native_t==cert.history_t
        # Intervene before a stalled STOP, or when a delayed pair close to
        # a goal still sees most of both surfaces beyond the stand band.
        near=bool(np.all((d[:,0]>.6)&(d[:,0]<1.)))
        needs=near and (self.after_stall or (delayed and np.all(d[:,1]>.85)))
        if needs or self.offset_plan:
            p=self.policy
            cloud=ev.compress(self.shared)
            cloud[:,2]+=p._camera_height-self.frames[-1][0][2]
            live_pts=conflict.binding.measured(p._object_map.clouds[p._target_object])
            if (cert.floor_id!=id(self.floor) or cert.category!=p._target_object
                    or not conflict.overlap(cloud,live_pts) or conflict.book(p).matches(cloud)
                    or any(r['t']==self.t and r['vote']=='no' for r in self.bank)):
                return self.finish('stale_offset_authority')
            action=self._offset(cert.serial,self.g,clouds,remaining,needs)
            if action:
                self.last_forward=None
                self.log('native_joint_live',key=cert.key,track=self.track,measured=len(live_pts))
                return action
        return super().dock()

    def finish(self,reason):
        self.offset_plan=None
        return super().finish(reason)


def install(dst):
    conflict.binding.install(dst,binder=conflict.Binder(),controller_type=Controller)
    from vlfm.policy.base_objectnav_policy import BaseObjectNavPolicy
    old=BaseObjectNavPolicy.act

    @wraps(old)
    def recorded(p,*args,**kwargs):
        result=old(p,*args,**kwargs)
        p._relink_action=int(result[0].item())
        return result
    BaseObjectNavPolicy.act=recorded
