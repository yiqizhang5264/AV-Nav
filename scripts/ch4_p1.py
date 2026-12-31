"""P1 intervention after a real failed acquisition. Does not decide category/STOP."""
import math

import numpy as np

import ch4_early_live as early
from ch4_sector_live import route


STEP, TURN = early.STEP, early.TURN
PIXEL_MARGIN = .05  # same target image margin used by the framing planner


def classify(check, proj, nboxes, yolo_empty):
    if check.get('reason') == 'no_unique_live_mask':
        if nboxes == 0:
            return 'miss' if yolo_empty else 'unverified'
        return 'multi' if nboxes > 1 else 'mask'
    if not proj or check.get('reason') == 'surface_outside_camera':
        return 'extent'
    if check.get('measured_edge') or check.get('detector_clipped'):
        return 'edge'
    if check.get('in_frame', 1.) < 1:
        return 'extent'
    return 'depth'


def changes(pos, old, center):
    a, b = (np.asarray(v, float)-center for v in (pos, old))
    da, db = math.hypot(*a), math.hypot(*b)
    azimuth = abs(route.turn(math.degrees(math.atan2(*a[::-1])-math.atan2(*b[::-1]))))
    return azimuth, abs(da-db)


def utility(failures, xy, shot, center, steps, left, reserve, linked):
    """Geometry-based proxy, not calibrated probabilities. Only past data.

    Gain is one unit for a new direction (one sensor turn), scale (one
    translation), or correction of a measured framing error. The price of a
    full unit is capped at a 45-degree traverse plus two viewing turns.
    """
    last = failures[-1]
    cause = last['reason']
    d = math.dist(xy, center)
    moves = [changes(xy, e['xy'], center) for e in failures]
    view = min(min(1., max(a/TURN, r/STEP)) for a,r in moves)
    lateral = min(min(1., a/TURN) for a,_ in moves)
    margin = max(0., min(1., float(shot['edge']) / PIXEL_MARGIN))
    gain = view
    if cause in ('edge', 'extent', 'geometry_changed'):
        # The projected hull could already be inside while the measured mask
        # crossed a border. A new view with more background can correct this.
        improvement = max(0., margin-last['margin'])
        gain = max(improvement, margin*view)
    elif cause in ('multi','depth','mask'):
        # Lateral motion, not pure motion along the same ray, separates layers.
        gain = lateral
    elif cause in ('route_or_safety','actual_stand'):
        # Distance from failed destinations, not from current stuck pose.
        gain = min(1., min(math.dist(xy,e['goal'])/STEP for e in failures
                           if e['reason'] in ('route_or_safety','actual_stand')))
    if linked and cause in ('miss','unverified','multi','mask','depth'):
        gain = max(gain, view)
    persist = len(failures)>=2 and all(e['reason']==cause for e in failures[-2:])
    # A second fruitless observation discounts the same kind of acquisition.
    # For confirmed YOLO runs with no renewed same-instance measurement, only
    # a genuinely new aspect justifies a third trip, not a radial shuffle.
    if persist and not linked:
        if cause=='miss':
            gain = lateral
        gain /= 2.
    price = min(math.ceil(d*math.pi/4/STEP)+2, max(0, left-reserve))
    net = gain - steps/max(1, price)
    if left < steps+reserve:
        net = min(net, -1.)
    return dict(gain=float(gain), novelty=float(view), lateral=float(lateral),
                margin=margin, cost=steps, reserve=reserve, remaining=left,
                price=price, repeated=persist, linked=linked, net=float(net))


def choose(scores, queue):
    # Unavailable geometry must never outrank a safe alternative. A strict
    # tie favours the original repair. Native exploration has value zero.
    best = max(queue,key=lambda key:scores.get(key,{}).get('net',-math.inf))
    if best not in scores or scores[best]['net']<=0:
        return 'defer',None
    return ('retry' if best==queue[0] else 'switch'),best


class Controller(early.Controller):
    def plan_round(self):
        self._trials = {}
        self._parked = {}
        self._seen = -1
        self._shot = None
        return super().plan_round()

    def log(self,event,**kw):
        super().log(event,**kw)
        if event=='update' and kw['info'].get('matched') and kw['info'].get('updated'):
            self._seen=self.t
        if event=='exposure':
            self._shot=(self.t,kw['slot'],kw['check'],kw['projected'])
        if event not in ('station_failure','use_actual_stance'):
            return
        slot=kw['station']
        reason=kw.get('reason','route_or_safety')
        proj=None
        if reason=='visibility':
            if not self._shot or self._shot[:2]!=(self.t,slot):
                raise RuntimeError('P1 missing actual exposure')
            _,_,check,proj=self._shot
            reason=classify(check,proj,len(self.boxes),
                            self.yolo_boxes is not None and not len(self.yolo_boxes))
        margin=float((proj or {}).get('edge',0.))/PIXEL_MARGIN
        self._trials.setdefault(slot,[]).append(dict(
            t=self.t,reason=reason,xy=tuple(self.xy),
            goal=self.plan_doc.goals['ABC'.index(slot)].xy,
            margin=max(0.,min(1.,margin))))

    def score(self,slot,failures,linked):
        pos=np.asarray(self.plan_doc.goals['ABC'.index(slot)].xy,float)
        shot=self.aim_at(pos)
        if not shot:
            return None
        if any(math.dist(pos,p['pose'][:2])<STEP-1e-6 for p in self.exposures):
            return None
        start,goal=route.cell(self.xy),route.cell(pos)
        path=route.search(self.free,start,goal)
        if not path:
            return None
        dist=sum(math.dist(a,b)*route.CELL for a,b in zip(path,path[1:]))
        turns=abs(route.turn(shot['yaw']-self.yaw))/TURN
        tilt=abs(shot['pitch']-self.pitch)/max(1.,abs(self.policy._pitch_angle_offset))
        steps=max(1,math.ceil(dist/STEP-1e-5)+round(turns)+round(tilt))
        # Stop and translating toward the historical surface need budget too.
        radius=math.dist(pos,self.g['center'])
        reserve=1+math.ceil(radius/STEP)
        left=min(self.available-(self.t-self.begin),499-self.t)
        return utility(failures,pos,shot,np.asarray(self.g['center']),steps,left,reserve,linked)

    def arbitrate(self):
        slot=self.queue[0]
        history=self._trials[slot]
        linked=self._seen>history[0]['t']
        # Never cycle parked stations or reissue a previously spent attempt.
        eligible=[slot]+[s for s in self.queue[1:] if s not in self._trials]
        scores={}
        for s in eligible:
            result=self.score(s,history,linked)
            if result is not None:
                scores[s]=result
        decision,choice=choose(scores,eligible)
        self.log('p1_decision',decision=decision,reason=history[-1]['reason'],track=self.track,
                 rid=self.round,station=slot,attempt=self.attempt,history=history,
                 linked_t=self._seen,selected=choice,eligible=eligible,scores=scores)
        if decision=='defer':
            return False
        if decision=='switch':
            self._parked[slot]=self.attempt
            # Preserve the frozen representative set, all earlier photos and
            # their order. No fabricated single-view result after dropping a slot.
            self.queue=[choice]+[s for s in self.queue if s not in (choice,slot)]+[slot]
            self.station_order=tuple(p['station'] for p in self.exposures)+tuple(self.queue)
            self.attempt=1
            self.waypoints,self.visited,self.last_forward=[],{},None
            self.here_checked=None
            self.measured_candidate=(self.t,None)
            self.log('station_order',queue=self.queue,plan_key=self.plan_doc.key,
                     k=len(self.plan_doc.groups))
        return True

    def advance(self):
        # Use the inherited proposal and all body/area/visibility constraints.
        # A locally certified actual-stance adjustment needs no new trip.
        if self.phase=='repair' and not self.level():
            if not self.plan(True):
                return self.finish('infeasible')
            if not self.arbitrate():
                return self.finish('p1_deferred')
        elif self.phase=='trip' and self.queue and self.queue[0] in self._parked:
            self.attempt=self._parked.pop(self.queue[0])
            if not self.arbitrate():
                return self.finish('p1_deferred')
        return super().advance()


def install(dst):
    early.conflict.binding.install(dst,binder=early.conflict.Binder(),controller_type=Controller)
