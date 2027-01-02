"""Opt-in station replacement in the historical guard and name-based controllers."""
import dataclasses
import math
import time
import numpy as np

import ch4_opportunity as value
import ch4_review_guard as guard
import ch4_name_live as name_live
from ch4_sector_live import heading, route, review, local, tg


class Opportunity:
    def plan_round(self):
        self._shortfall={}
        self._sample=None
        self._last_view=None
        self._last_failed=None
        return super().plan_round()

    def log(self,event,**kw):
        super().log(event,**kw)
        if event=='native_bound' and 'yes' in kw.get('votes',{}).values():
            self._native_ok=self.t
        if event=='review_request':
            self._submitted=self.t
        if event=='update' and kw['info'].get('updated'):
            self._linked=self.t
        if event=='exposure':
            self._last_view=(self.t,kw['slot'],kw['check'],kw.get('projected'),self.frames[-1])
        if event=='station_failure':
            slot=kw['station']
            self._last_failed=(self.t,slot,kw['reason'])
            if kw['reason']=='visibility' and self._last_view and self._last_view[:2]==(self.t,slot):
                self._record(slot,*self._last_view[2:])

    def _record(self,slot,check,proj,frame):
        if self._sample is None:
            self._sample=value.sample_surface(self.source)
        if self._sample is None:
            return
        yolo=self.yolo_boxes
        empty=(check.get('reason')=='no_unique_live_mask' and check.get('geometry_before_binding')
               and check.get('n',0)>0 and check.get('in_frame')==1 and proj is not None
               and yolo is not None and not len(yolo) and not len(self.boxes))
        box=(proj or {}).get('bbox')
        edge=check.get('measured_edge') or check.get('detector_clipped')
        touches=np.zeros(4,bool)
        if edge:
            for obj in self.boxes:
                a,b,c,d=obj['box']
                touches |= np.array([a,b,640-c,480-d])<=1
            if not touches.any():
                touches[:]=True
        e=dict(value.weights(self._sample,frame,self.f),t=self.t,xy=self.xy.copy(),
               miss=bool(empty),width=value.scale(box) if box else 0.,sides=touches,
               ambiguous=len(self.boxes)>1 or (yolo is not None and len(yolo)>1))
        self._shortfall.setdefault(slot,[]).append(e)

    def _can_land(self,slot,x):
        if route.cell(x) not in self.landing_cells[slot]:
            return False
        origin,center=self.landing_windows[slot]
        if center is not None and abs(route.turn(heading(*(x-origin))-center))>45.+1.e-8:
            return False
        if any(math.dist(x,v['pose'][:2])<.25-1.e-10 for v in self.exposures):
            return False
        if any(math.dist(x,self.plan_doc.goals['ABC'.index(k)].xy)<.25-1.e-10 for k in self.queue[1:]):
            return False
        aim=self.aim_at(x)
        return bool(aim and not any(math.dist(x,p)<.05 and abs(route.turn(aim['yaw']-y))<1
                              and abs(aim['pitch']-tilt)<1 for p,y,tilt in self.failed_poses))

    def _pool(self,slot,current):
        """One representative per search objective within this station's angular sector."""
        cells=sorted(self.landing_cells[slot])
        if not cells:
            return [current],False
        xy=route.metric(np.asarray(cells))
        v=xy-self.g['center']
        theta=np.degrees(np.arctan2(v[:,1],v[:,0]))-self.g['front_yaw_deg']
        offset=np.abs((theta[:,None]-np.array(self.plan_doc.refs)[None]+180)%360-180)
        gap=np.linalg.norm(xy-self.xy,axis=1)
        keep=(offset[:, 'ABC'.index(slot)]<=offset.min(1)+1.e-7)&(gap>=.25)
        keep &= np.linalg.norm(xy-current,axis=1)>=.25-1.e-7
        xy=xy[keep]
        if len(xy)<=value.ROUTE_TRIALS:
            return [current,*xy],True
        # Include inexpensive radial and lateral candidates and a point with
        # extra framing distance. Rank only after checking each executable path.
        near=np.linalg.norm(xy-self.xy,axis=1)
        axis=self.xy-self.g['center']
        axis=axis/max(.01,np.linalg.norm(axis))
        delta=xy-self.xy
        lat=delta@np.array([-axis[1],axis[0]])
        radial=delta@axis
        choices=[current]
        for scores in (near,abs(lat-.25)+abs(radial),abs(lat+.25)+abs(radial),abs(radial-.25)+abs(lat)):
            for i in np.argsort(scores,kind='stable'):
                if all(math.dist(xy[i],old)>=.25-1.e-7 for old in choices):
                    choices.append(xy[i])
                    break
        return choices,False

    def _route_value(self,slot,goal,vol,g,support,hist,risk):
        if not self._can_land(slot,goal):
            return None
        face=self.aim_at(goal)['yaw']
        path,_,_=route.lattice(self.free,self.xy,self.yaw,goal,face,
                   tolerance=.24999,max_nodes=18000,terminal=lambda x:self._can_land(slot,x),
                   view_cost=self.endpoint_cost(goal,face),travel_risk=risk)
        if not path:
            return None
        xy=np.asarray(path[-1])
        shot=self.aim_at(xy)
        if not shot or value.outside(g,self.points,xy,shot['yaw'],shot['pitch']).any():
            return None
        if vol.visibility(g,xy[None],np.array([shot['yaw']]),np.array([shot['pitch']]),support)[0]:
            return None
        evidence=value.gain(g,self._sample,vol,hist,xy,shot)
        left=min(499-self.t,self.available-(self.t-self.begin))
        pose=dict(xy=self.xy,yaw=self.yaw,pitch=self.pitch)
        try:
            stats=value.priced(evidence,pose,path,shot,left,math.dist(xy,self.g['center']))
        except ValueError:  # non-lattice metadata must not authorize stopping or switching
            return None
        return dict(stats,goal=goal,landing=xy,yaw=shot['yaw'],pitch=shot['pitch'])

    def _arbitrate(self):
        slot=self.queue[0]
        rows=self._shortfall.get(slot,[])
        if not rows or self._last_failed!=(rows[-1]['t'],slot,'visibility'):
            return True
        current=np.asarray(self.plan_doc.goals['ABC'.index(slot)].xy)
        protected=(bool(self.exposures) or any(x['ambiguous'] for x in rows)
            or getattr(self,'_native_ok',-1)>=self.begin or getattr(self,'_submitted',-1)>=self.begin
            or getattr(self,'_linked',-1)>rows[0]['t']
            or self.policy._object_map.has_object(self.policy._target_object)
            or (self.t>rows[-1]['t'] and len(self.boxes)>0))
        if protected or math.dist(self.xy,current)<.25 or self._sample is None:
            self.log('value_preserved',reason='live_evidence' if protected else 'local_or_sparse',slot=slot)
            return True
        clock=time.monotonic()
        g=dict(self.g,surface=self.source,feature_hull=self.vertices)
        vol=local._Volume(g,self.xy,local_floor=True)
        keys,trail=local._keys(self.frames,np.asarray(g['center']),g['height'])
        for i in keys:
            vol.integrate(*self.frames[i])
        self.stand_grid(vol,trail,{})
        support,proxy=vol.support(g)
        if not support or proxy:
            return True
        pool,complete=self._pool(slot,current)
        risk=self.travel_risk()
        scores=[self._route_value(slot,q,vol,g,support,rows,risk) for q in pool]
        action,i=value.select(scores,rows,len(self.queue)==1,protected,complete)
        self.log('value_decision',track=self.track,rid=self.round,slot=slot,
                 attempt=self.attempt,decision=action,selected=i,history=[x['t'] for x in rows],
                 n_support=len(self._sample),complete=complete,scores=scores,
                 unresolved=list(self.queue),elapsed=time.monotonic()-clock)
        if action=='defer':
            return False
        if action=='replace':
            pos=pool[i]
            fit=self.aim_at(pos)
            goals=list(self.plan_doc.goals)
            j='ABC'.index(slot)
            vec=pos-self.g['center']
            a=goals[j].theta
            theta=a+route.turn(heading(*vec)-self.g['front_yaw_deg']-a)
            goals[j]=review.Station(tuple(map(float,pos)),float(theta),math.hypot(*vec),float(fit['edge']),True)
            self.plan_doc=dataclasses.replace(self.plan_doc,goals=tuple(goals))
            self.saved_shots[slot]=fit
            self.measured_candidate=(self.t,None)
            self.here_checked=None
            for v in self.exposures:
                v['plan_key']=self.plan_doc.key
            self.log('value_station',station=slot,plan=self.plan_doc,original=current,attempt=self.attempt)
            self.log('station_order',queue=self.queue,plan_key=self.plan_doc.key,k=len(self.plan_doc.groups))
        return True

    def advance(self):
        if self.phase=='repair' and not self.level():
            if not self.plan(True):
                return self.finish('infeasible')
            if not self._arbitrate():
                return self.finish('value_deferred')
        return super().advance()


class Guard(Opportunity,guard.Controller):
    pass


class Name(Opportunity,name_live.Controller):
    pass


def install_guard(dst):
    guard.key.oc.reconcile.install(dst,use_latest=True,controller_type=Guard)


def install_name(dst):
    guard.key.oc.reconcile.install(dst,use_latest=True,controller_type=Name)
