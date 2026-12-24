"""Single episode hook for the deployed policy. Only on-board policy observations enter control."""
import dataclasses, hashlib, inspect, io, itertools, json, math, os, textwrap, time
import atexit, gc, weakref
from pathlib import Path
from urllib.parse import urlparse
import numpy as np
from PIL import Image
import ch4_view_route as route
import ch4_trip_geometry as tg
import ch4_sector_review as review
from ch4_final_three import call
import ch4_local_sector as local
from ch4_live_signal import LiveSignal


def conv(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,Path):return str(value)
    if dataclasses.is_dataclass(value):return dataclasses.asdict(value)
    raise TypeError(type(value).__name__)


def shot_data(rgb):
    buf=io.BytesIO()
    Image.fromarray(rgb).save(buf,format='PNG')
    return buf.getvalue()


def compact(g):
    return {k:v for k,v in g.items() if k in ('size','front','center','bottom_z_m','height','front_yaw_deg','tangent')}


def detections(d,target):
    result=[]
    for b,score,name in zip(d.boxes.tolist(),d.logits.tolist(),d.phrases):
        if name not in target.split('|'):continue
        box=np.clip(np.array(b).reshape(4),0,1)*[640,480,640,480]
        result.append(dict(box=box.tolist(),score=float(np.asarray(score).item()),mask=None))
    return result


def heading(x,y):
    return math.degrees(math.atan2(y,x))


def yaw_action(actual,goal):
    e=route.turn(goal-actual)
    return None if abs(e)<15.001 else (2 if e>0 else 3)


def visible(frame,points,f):
    pos,axes,d=frame
    p=(points-pos)@axes
    z=p[:,2]
    x=np.floor(320+f*p[:,0]/np.maximum(z,.01)).astype(int)
    y=np.floor(240+f*p[:,1]/np.maximum(z,.01)).astype(int)
    ok=(x>=0)&(x<640)&(y>=0)&(y<480)&(z>=.5)&(z<5.)
    source=d[y.clip(0,479),x.clip(0,639)]
    supported=ok&(source>=.5)&(source<5)&(np.abs(z-source)<=.08)
    return ok,supported


def enough_dock_points(count,total):
    # The denominator stays the entire cloud, including points outside the image.
    return total>0 and count>=min(20,total) and count/total>=.10


SIDE_UNKNOWN_FRACTION = 0.005


def check_shot(frame,points,f):
    pos,R,d=frame
    sides=[]
    for offset in (0,608):
        y,x=np.mgrid[0:480,offset:offset+32]
        u=(x+.5-320)/f;v=(y+.5-240)/f
        depth=d[:,offset:offset+32]
        h=local.BODY_H+depth*(R[2,0]*u+R[2,1]*v+R[2,2])
        unknown=(depth<.5)|~np.isfinite(depth)
        near=(~unknown)&(np.abs(h)>.05)&(np.abs(depth*u)<.6)
        sides.append(dict(near=int(near.sum()),unknown=int(unknown.sum())))
    inframe,support=visible(frame,points,f)
    med=np.median(points[:,2])
    bands=[points[:,2]<=med,points[:,2]>=med]
    ratios=[float(support[m].mean()) for m in bands]
    clear=all(s['near']==0 and s['unknown']<=SIDE_UNKNOWN_FRACTION*32*480 for s in sides)
    ok=clear and bool(inframe.all()) and support.mean()>=.25 and min(ratios)>=.2
    return dict(valid=bool(ok),sides=sides,in_frame=float(inframe.mean()),supported=float(support.mean()),bands=ratios)


def floor_route(free,xy,plan):
    stations=plan.representatives
    positions={k:plan.goals['ABC'.index(k)].xy for k in stations}
    positions['X']=xy
    edges={}
    for a,b in itertools.combinations(positions,2):
        path=route.search(free,route.cell(positions[a]),route.cell(positions[b]))
        if not path:return None
        edges[a,b]=edges[b,a]=sum(math.dist(u,v) for u,v in zip(path,path[1:]))*route.CELL
    return min(itertools.permutations(stations),key=lambda p:sum(edges[a,b]for a,b in zip(('X',)+p,p)))


@dataclasses.dataclass
class ReviewBudget:
    track:str
    boxes:set
    center:np.ndarray
    xy:np.ndarray
    t:int
    rounds:int


def continue_track(ledger, candidate, xy, t):
    """Carry a per-object budget across proposals even if the shape estimate moves.

    Only detections that passed 3-D association can link two observations.
    An image alone is not an identity as it may contain several instances.
    """
    sources={tuple(k) for k in candidate['associated_boxes']}
    direct=[record for record in ledger.values() if not record.boxes.isdisjoint(sources)]
    matches=direct or [record for record in ledger.values()
                       if math.dist(record.center,candidate['center'])<.45]
    if len(matches)>1:return None,'ambiguous_history'
    if not matches:return None,None
    prior=matches[0]
    if prior.rounds>=3:return prior,'round_limit'
    if t-prior.t<20 or math.dist(xy,prior.xy)<.5:return prior,'no_new_baseline'
    return prior,None


class Controller:
    review_guard = False
    region_priority = False
    consider_measured = False
    local_floor = False
    ray_regions = False
    signal_type = LiveSignal
    # Legacy entry points retain one replacement after the initial attempt.
    max_station_replacements = 1

    def __init__(self,dst):
        self.dst=dst/'active'
        self.dst.mkdir()
        ident=json.loads((dst/'identity.json').read_bytes())
        self.uid=str(ident['scene'])+':'+str(ident['row_index'])
        self.port=urlparse(os.environ['OPENAI_BASE_URL']).port
        self.model=os.environ['BELIEFMAPNAV_LLM_MODEL']
        self.t=-1
        self.raw=[]
        self.signal=None
        self.frames=[]
        self.events=(self.dst/'events.jsonl').open('x',buffering=1)
        self.floor=None
        self.phase='native'
        self.started=0
        self.planned_rounds=0
        self.round_cap=int(os.getenv("CH4_OA_GLOBAL_ROUNDS","0"))
        self.by_floor={}
        self.negative=[]
        self.history=[]
        self.relax=False
        self.last_yaw_probe=-10
        self.probe_turns=0
        self.failed=0
        if self.review_guard:
            from ch4_object_memory import ObjectMemory
            self.object_memory=ObjectMemory()
            self.yolo_frame=None

    def log(self,event,**kw):
        self.events.write(json.dumps(dict(t=self.t,event=event,phase=self.phase,**kw),default=conv,ensure_ascii=False)+'\n')

    def close(self):
        # B.act retains this callback's controller. Drop map references before
        # Open3D tears down its allocator, including in a failed Habitat worker.
        self.events.close()
        self.frames.clear()
        self.floor=None
        self.by_floor.clear()
        gc.collect()

    def archive(self):
        self.shelved[self.track]=ReviewBudget(self.track,self.lineage.copy(),
            self.g['center'].copy(),self.xy.copy(),self.t,self.round)

    def finish(self,reason):
        self.log('return_to_native',reason=reason)
        if self.phase!='native':self.archive()
        self.phase='native'
        self.relax=True
        return self.level()

    def level(self):
        return 5 if self.pitch>1 else 4 if self.pitch< -1 else None

    def plan_round(self):
        self.planned_rounds+=1
        if self.round_cap and self.planned_rounds>self.round_cap:
            raise RuntimeError("round budget exceeded")
        self.anchor=np.array(self.g['center'])
        self.exposures=[]
        self.round_start=self.t
        self.tried=set()
        self.invalid=[]
        self.failed_poses=[]
        self.attempt=1
        self.phase='plan'

    def proposal(self,repair):
        g=dict(self.g,surface=self.points)
        return local.propose(g,self.frames,self.xy,self.uid,self.track,self.target,self.round,
                             self.t,invalid=self.invalid)

    def plan(self,repair=False):
        plan,free,report=self.proposal(repair)
        if self.region_priority and plan is not None:
            eligible={tuple(x) for x in report.pop('landing_cells')}
            report['connected_count']=len(eligible)
            self.measured_candidate=(self.t,report.get('measured_candidate'))
        self.log('proposal',track=self.track,rid=self.round,repair=repair,plan=plan,
                 geometry=compact(self.g),report=report)
        if plan is None:return False
        if repair:
            old=self.plan_doc
            slot=self.queue[0]
            i='ABC'.index(slot)
            # Never change K after the round was frozen or relabel an old view.
            candidate=plan.goals[i]
            if any(math.dist(v['pose'][:2],candidate.xy)<.25-1e-9 for v in self.exposures):return False
            if any(math.dist(old.goals['ABC'.index(s)].xy,candidate.xy)<.25-1e-9 for s in self.queue[1:]):return False
            goals=list(old.goals);goals[i]=candidate
            self.plan_doc=dataclasses.replace(old,goals=tuple(goals))
            for v in self.exposures:v['plan_key']=self.plan_doc.key
        else:
            self.plan_doc=plan
            order=floor_route(free,self.xy,plan)
            if order is None:return False
            self.queue=list(order)
        self.free=free
        if self.region_priority:
            if not repair:
                self.landing_cells={}
                self.landing_windows={}
            window=report.get('sector90',{})
            center=None if window.get('mode','narrow')=='narrow' else window['center']
            for name in self.queue[:1] if repair else self.queue:
                self.landing_cells[name]=eligible
                self.landing_windows[name]=(np.asarray(self.g['center']).copy(),center)
        self.phase='trip'
        self.waypoints=[]
        self.visited={}
        self.log('station_order',queue=self.queue,plan_key=self.plan_doc.key,k=len(self.plan_doc.groups))
        return True

    def failure(self,reason):
        name=self.queue[0]
        # attempt is one-based. Each station shares its quota across all failure
        # reasons. A replacement cannot change the round or its action budget.
        remaining=self.max_station_replacements-(self.attempt-1)
        self.log('station_failure',station=name,attempt=self.attempt,reason=reason,xy=self.xy,
                 track=self.track,rid=self.round,replacements_left=remaining)
        if remaining<=0:return self.finish('station_retry_exhausted')
        self.invalid.append(self.plan_doc.goals['ABC'.index(name)].xy)
        if reason in ('visibility','actual_stand'):
            self.invalid.append(self.xy.copy())
            self.failed_poses.append((self.xy.copy(),self.yaw,self.pitch))
        self.attempt+=1
        self.phase='repair'
        if self.level():return self.level()
        return self.advance()

    def endpoint_cost(self,goal,face):
        return None

    def stand_grid(self,vol,trail,proof):
        # The station distance gate does not apply to the post-confirmation dock.
        if self.ray_regions and self.phase != 'dock':
            return vol.navigation(self.xy,trail,proof,regional=True,
                                  region_geometry=dict(self.g,surface=self.points))
        if self.region_priority:
            return vol.navigation(self.xy,trail,proof,regional=True)
        return vol.navigation(self.xy,trail,proof)

    def travel_risk(self):
        return None

    def arrived(self,goal,terminal):
        return math.dist(self.xy,goal)<.25-1e-5 and terminal(self.xy)

    def check_framing(self,check,projection):
        return check

    def motor(self,goal,face,terminal):
        if not self.waypoints:
            pts,cost,n=route.lattice(self.free,self.xy,self.yaw,np.asarray(goal),face,
                         tolerance=.24999,max_nodes=18000,terminal=terminal,
                         view_cost=self.endpoint_cost(goal,face),travel_risk=self.travel_risk())
            self.log('route',goal=goal,points=pts,cost=cost,nodes=n)
            if not pts:return None
            self.waypoints=list(pts)
        while len(self.waypoints)>1 and math.dist(self.waypoints[0],self.xy)<.07:
            self.waypoints.pop(0)
        pt=self.waypoints[0]
        key=tuple(np.round([*self.xy,self.yaw],2))
        self.visited[key]=self.visited.get(key,0)+1
        if self.visited[key]>2 or math.dist(pt,self.xy)<.06:return None
        native=int(self.policy._pointnav(np.asarray(pt),stop=False).item())
        act=route.endpoint_action(native,self.yaw,pt-self.xy,self.free,self.xy,True,True)
        if self.visited[key]>1:act=route.tracked_action(self.yaw,pt-self.xy,self.free,self.xy)
        if act==1:
            end=self.xy+.25*tg.unit(self.yaw)
            if not route.clear(self.free,self.xy,end):return None
            # Stop any forward action intersecting a newly measured body-height point.
            p,R,d=self.frames[-1]
            v,u=np.mgrid[0:480:4,0:640:4]
            z=d[::4,::4]
            fl=np.stack([(u+.5-320)*z/self.f,(v+.5-240)*z/self.f,z],-1)@R.T
            fwd=fl[:,:,:2]@tg.unit(self.yaw)
            side=fl[:,:,:2]@tg.unit(self.yaw+90)
            coll=(z>=.5)&(z<5.)&(.88+fl[:,:,2]>.04)&(.88+fl[:,:,2]<.88)&(fwd>0)&(np.maximum(fwd-.25,0)**2+side**2<.18**2)
            if coll.any():return None
        self.log('control',suggestion=native,action=act,waypoint=pt)
        return act
    def aim_at(self,xy):
        return local.aim(self.g,xy)

    def exposure_check(self):
        return check_shot(self.frames[-1],self.points,self.f),tg.frame(self.g,self.xy,self.yaw,self.pitch)

    def advance(self):
        if self.phase in ('plan','repair'):
            if self.level():return self.level()
            if not self.plan(self.phase=='repair'):return self.finish('infeasible')
        if self.phase=='dock':return self.dock()
        slot=self.queue[0]
        goal=self.plan_doc.goals['ABC'.index(slot)].xy
        def acceptable(x):
            if any(math.dist(x,v['pose'][:2])<.25-1e-10 for v in self.exposures):return False
            if self.region_priority:
                # A tolerance disk must not turn a rejected pose into a valid
                # substitute. Apply identically in arrived() and lattice().
                if route.cell(x) not in self.landing_cells[slot]:return False
                origin,center=self.landing_windows[slot]
                if center is not None and abs(route.turn(heading(*(x-origin))-center))>45.+1e-8:
                    return False
            aim=self.aim_at(x)
            return aim is not None and not any(math.dist(x,p)<.05 and abs(route.turn(aim['yaw']-y))<1
                                               and abs(aim['pitch']-tilt)<1 for p,y,tilt in self.failed_poses)
        if not self.arrived(goal,acceptable):
            if self.level():return self.level()
            aim=self.aim_at(np.asarray(goal))
            if not aim:return self.failure('geometry_changed')
            action=self.motor(goal,aim['yaw'],acceptable)
            if action is None:return self.failure('route_or_safety')
            return action
        shot=self.aim_at(self.xy)
        if self.consider_measured:
            at,measured=self.measured_candidate
            if at==self.t and measured and math.dist(self.xy,goal)<1e-6:
                shot=measured
                self.log('current_view_selected',station=slot,shot=shot)
        orient=yaw_action(self.yaw,shot['yaw'])
        if orient:return orient
        if abs(self.pitch-shot['pitch'])>1:return 4 if self.pitch<shot['pitch'] else 5
        # Certify the reached body centre in the updated measured room, even if the plan was valid.
        vol=local._Volume(self.g,self.xy,local_floor=self.local_floor)
        keys,trail=local._keys(self.frames,np.asarray(self.g['center']),self.g['height'])
        for i in keys:vol.integrate(*self.frames[i])
        proof={}
        self.free,approved=self.stand_grid(vol,trail,proof)
        passed=bool(len(approved) and np.min(np.linalg.norm(approved-self.xy,axis=1))<=.036)
        self.log('arrival',actual=self.xy,goal=goal,passed=passed,proof=proof)
        if not passed:return self.failure('actual_stand')
        check,proj=self.exposure_check()
        check=self.check_framing(check,proj)
        name=f'{self.track}_r{self.round}_{slot}_{self.attempt}_t{self.t}'
        png=shot_data(self.rgb)
        (self.dst/(name+'.png')).write_bytes(png)
        self.log('exposure',name=name,slot=slot,goal=goal,check=check,projected=proj,actual=self.xy)
        if self.review_guard and self.reject_empty_station(check,proj):
            return self.finish('observed_no_target')
        if not (proj and check['valid']):return self.failure('visibility')
        v=dict(uid=self.uid,track_id=self.track,round_id=self.round,plan_key=self.plan_doc.key,
               station=slot,t=self.t,name=name,valid=True,revalidated=False,designated=True,
               pose=[*map(float,self.xy),float(self.yaw),float(self.pitch)],bbox=proj['bbox'],
               png=png,rgb_sha256=review.sha(self.rgb.tobytes()))
        return self.accept_station(v)

    def accept_station(self,v):
        if self.reconsider_at_station():
            self.round+=1
            self.plan_round()
            return self.advance()
        self.exposures.append(v)
        self.queue.pop(0)
        if self.queue:
            self.waypoints=[]
            self.visited={}
            self.attempt=1
            if self.level():return self.level()
            return self.advance()
        return self.verify()

    def verify(self):
        for v in self.exposures:
            x,y,yaw,pitch=v['pose']
            proj=tg.frame(self.g,np.array([x,y]),yaw,pitch)
            if not proj:return self.finish('final_geometry_reject')
            v.update(revalidated=True,bbox=proj['bbox'])
        payload=review.request(self.plan_doc,self.plan_doc.key,self.exposures,self.model)
        manifest=[{k:i for k,i in v.items() if k!='png'} for v in self.exposures]
        self.log('review_request',track=self.track,plan=self.plan_doc,views=manifest)
        answer=call(self.port,'/v1/chat/completions',json.dumps(payload,allow_nan=False).encode())
        self.log('review_response',answer=answer)
        verdict=review.parse(answer,self.model,self.plan_doc)
        self.log('review',result=verdict,k=len(manifest))
        if verdict['verdict']!='positive':
            if verdict['verdict']=='negative':self.negative.append((self.g['center'].copy(),self.t))
            return self.finish(verdict['verdict'])
        self.phase='dock'
        self.waypoints=[]
        self.visited={}
        self.dock_goal=None
        return self.dock()

    def dock(self):
        from scipy.spatial import cKDTree
        tree=cKDTree(self.points[:,:2])
        dist,idx=tree.query(self.xy)
        face=heading(*(self.g['center']-self.xy))
        seen=visible(self.frames[-1],self.points,self.f)[1]
        self.log('dock_check',distance=dist,bearing=face,support=int(seen.sum()))
        if .35<=dist<=.85 and self.free[route.cell(self.xy)]:
            act=yaw_action(self.yaw,face)
            if act:return act
            if enough_dock_points(int(seen.sum()),len(self.points)):
                self.policy._called_stop=True
                return 0
        if self.level():return self.level()
        if self.dock_goal is None:
            cells=(np.argwhere(self.free)-route.O)*route.CELL
            ds=tree.query(cells)[0]
            use=(ds>=.47)&(ds<=.70)
            costs=np.linalg.norm(cells-self.xy,axis=1)+np.abs(ds-.6)
            for i in np.argsort(costs):
                if not use[i] or math.dist(cells[i],self.xy)<.05:continue
                self.dock_goal=cells[i];break
            if self.dock_goal is None:return self.finish('no_dock_region')
        act=self.motor(self.dock_goal,route.turn(30*round(face/30)),lambda p:.35<=tree.query(p)[0]<=.85)
        return act if act is not None else self.finish('dock_route_exhausted')

    def reconsider_at_station(self):
        return False

    def request_round(self,info,delta):
        return info['updated'] and max(delta,info['drift_m'])>=.15

    def prior_budget(self,candidate):
        return continue_track(self.shelved,candidate,self.xy,self.t)

    def decide(self):
        p=self.policy
        if self.review_guard:
            from ch4_native_guard import protect_native
            if protect_native(self):return None
        if not p._climb_stair_over or getattr(p._obstacle_map,'_look_for_downstair_flag',False):
            if self.phase!='native':self.finish('stairs')
            self.relax=False
            return None
        if self.relax:
            if self.level():return self.level()
            self.relax=False
        if self.phase!='native':
            if self.t-self.begin>=self.available:return self.finish('budget')
            if self.boxes and self.phase!='dock':
                g,points,info=self.signal.update(self.g,self.points,self.frames[-1],self.rgb,self.boxes)
                if info['matched']:
                    self.g,self.points=g,points
                    delta=math.dist(self.anchor,self.g['center'])
                    self.log('update',info=info,drift=delta,geometry=compact(self.g))
                    if self.request_round(info,delta) and self.round<3 and (
                            not self.round_cap or self.planned_rounds<self.round_cap):
                        self.round+=1
                        self.plan_round()
            return self.advance()
        g,points,info=self.signal.propose(self.frames,self.rgb,self.boxes,self.t)
        if self.boxes:self.log('signal',info=info)
        if info['status']=='prior_failed':
            self.failed+=1
            if any('HTTP ' in str(r.get('error','')) for r in info['candidates']):
                raise RuntimeError('geometry service failure, see signal log')
        if self.t>=497:return None
        if info['status'] not in ('turn_only','review'):return None
        candidate=info['candidates'][info['index']]
        previous,reason=self.prior_budget(candidate)
        if reason:
            if previous and not previous.boxes.isdisjoint(map(tuple,candidate['associated_boxes'])):
                previous.boxes.add((self.t,info['index']))
            self.log('deferred',reason=reason,track=previous.track if previous else None,
                     rounds=previous.rounds if previous else None)
            return None
        if self.round_cap and self.planned_rounds>=self.round_cap:
            self.log('deferred',reason='episode_round_limit',rounds=self.planned_rounds,
                     matching_track=previous.track if previous else None)
            return None
        if info.get('action') in (2,3):
            if self.t-self.last_yaw_probe>1:self.probe_turns=0
            if self.probe_turns<2:
                self.last_yaw_probe=self.t
                self.probe_turns+=1
                return info['action']
        if g is None:return None
        self.g,self.points=g,points
        self.lineage={tuple(k) for k in candidate['associated_boxes']}
        self.lineage.add((self.t,info['index']))
        if previous:
            self.track=previous.track
            self.lineage.update(previous.boxes)
            self.round=previous.rounds+1
        else:
            self.started+=1
            self.track=f'instance{self.started}'
            self.round=1
        self.begin=self.t
        self.available=499-self.t
        self.log('trigger',track=self.track,rid=self.round,geometry=compact(g),points=len(points),
                 lineage=sorted(self.lineage))
        self.plan_round()
        return self.advance()

    def step(self,p,obs):
        self.policy=weakref.proxy(p)
        self.t+=1
        cache=p._observations_cache
        self.target=p._target_object.split('|')[0]
        self.f=float(p._fx)
        self.xy=np.array(cache['robot_xy'],float)
        self.yaw=math.degrees(float(cache['robot_heading']))
        self.pitch=float(p._pitch_angle)
        if self.floor is not p._obstacle_map:
            if self.phase!='native':self.archive()
            self.floor=p._obstacle_map
            self.origin_z=float(cache['robot_height'])
            self.phase='native'
            self.frames=[]
            # Keep the map reference so an unrelated floor cannot reuse its object id.
            self.shelved=self.by_floor.setdefault(id(self.floor),(self.floor,{}))[1]
            self.negative=[]
            self.signal=self.signal_type(self.target,self.port,self.dst)
            if self.review_guard:
                self.signal.object_memory=self.object_memory
                self.signal.origin_z=self.origin_z
        ext=np.asarray(cache['value_map_rgbd'][0][3])
        frame=(np.r_[self.xy,float(p._camera_height)+float(cache['robot_height'])-self.origin_z],
               ext[:3,:3].T.copy(),self.raw_depth)
        self.frames.append(frame)
        self.rgb=np.ascontiguousarray(obs['rgb'][0].detach().cpu().numpy()[:,:,:3])
        self.boxes=self.raw
        if self.review_guard:
            from ch4_review_guard import current_yolo
            self.yolo_boxes=current_yolo(self.yolo_frame,self.t,self.rgb)
            self.log('review_yolo',ran=self.yolo_boxes is not None,boxes=self.yolo_boxes)
            self.yolo_frame=None
        for box in self.boxes:
            box['mask']=np.asarray(p._mobile_sam.segment_bbox(self.rgb.copy(),box['box']))>0
        self.log('obs',xy=self.xy,yaw=self.yaw,pitch=self.pitch,boxes=[(b['box'],b['score']) for b in self.boxes],
                 native_cloud=bool(p._object_map.has_object(p._target_object)),floor=p._cur_floor_index,
                 step=int(p._num_steps))
        a=self.decide()
        if a is not None:
            self.log('override',action=a)
            p.mode='sector_'+self.phase
            if a in (4,5):p._pitch_angle+=(1 if a==4 else -1)*p._pitch_angle_offset
            import torch
            return torch.full_like(p._stop_action,int(a))
        return None


def install(dst, condition=None, *, controller_type=None):
    from vlfm.policy.habitat_policies import HabitatMixin
    from vlfm.policy.base_objectnav_policy import BaseObjectNavPolicy as B
    control=(controller_type or Controller)(dst)
    atexit.register(control.close)
    src=inspect.getsource(B.act)
    old_cache=HabitatMixin._cache_observations
    old_detect=B._get_object_detections
    old_goal=B._get_target_object_location
    def cache(p,observations):
        if not p._observations_cache:
            if control.review_guard:
                control.yolo_frame=None
                control.raw=[]
            z=observations['depth'][0].detach().cpu().numpy().reshape(480,640).copy()
            control.raw_depth=np.where((z>0)&(z<1),p._min_depth+z*(p._max_depth-p._min_depth),
                                        np.where(z>=1,p._max_depth,0.)).astype('float32')
        return old_cache(p,observations)
    def detect(p,rgb):
        client=p._coco_object_detector
        predict=client.predict
        control.raw=[]
        def capture(img):
            det=predict(img)
            control.raw=detections(det,p._target_object)
            if control.review_guard:
                # Freeze target aliases *before* the native confidence filter or DINO fallback.
                control.yolo_frame=(control.t+1, np.asarray(img).copy(), list(control.raw))
            return det
        client.predict=capture
        try:
            out=old_detect(p,rgb)
            if not control.raw:control.raw=detections(out[0],p._target_object)
            return out
        finally:
            client.predict=predict
    def goal(p,position):
        value=old_goal(p,position)
        if value is not None and any(math.dist(c,value[:2])<.45 and control.t-t<20 for c,t in control.negative):
            return None
        return value
    HabitatMixin._cache_observations=cache
    B._get_object_detections=detect
    B._get_target_object_location=goal
    # Keep sensor / SLAM / instance / obstacle updates and the native per-step tail exactly once.
    body=textwrap.dedent(src)
    a=body.index('    robot_xy = self._observations_cache["robot_xy"]',body.index('self._update_obstacle_map()'))
    b=body.index('    action_numpy = pointnav_action',a)
    body=body[:a]+'    pointnav_action = _sector_decide(self,observations)\n    if pointnav_action is None:\n'+textwrap.indent(body[a:b],'    ')+body[b:]
    ns=dict(B.act.__globals__,_sector_decide=control.step)
    if condition is not None:
        marker='    action_numpy = pointnav_action'
        assert body.count(marker)==1
        body=body.replace(marker,'    pointnav_action = _prefix_apply(self, pointnav_action)\n'+marker)
        ns['_prefix_apply']=condition
    exec(compile(body,'<single-policy-sector-hook>','exec'),ns)
    B.act=ns['act']
    (control.dst/'hook_digest.json').write_text(json.dumps(dict(before=review.sha(src.encode()),after=review.sha(body.encode()))))
