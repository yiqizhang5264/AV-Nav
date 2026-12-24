"""Opt-in BeliefMapNav re-observation hook. No structural templates or inference at trigger."""
from functools import partial
import math
import os
import numpy as np

import ch4_axis90 as arc
import ch4_sector_live as live
from ch4_oa_live import Engine
from ch4_oa_fusion import weight
from oa_score import yaw


class Controller(live.Controller):
    def __init__(self,dst):
        super().__init__(dst)
        self.headings={}
        self.net=None
        self.cached=None
        self.active_window=None
        self.last_check=None
        self.reached=set()
        self.pending=None

    def close(self):
        if self.net is not None:self.net.close()
        super().close()

    def plan_round(self):
        if self.track not in self.headings:
            self.headings[self.track]=arc.Heading(self.t)
            self.headings[self.track].fresh(self.xy,self.yaw,self.pitch)
        self.active_window=None
        self.last_check=None
        super().plan_round()

    def compute(self,repair=False,trial=False):
        state=self.headings[self.track]
        frozen=self.active_window if repair else None
        select=partial(arc.select_window,semantic=state.yaw,frozen=frozen)
        held=[]
        measured=None
        if self.consider_measured and self.t>self.begin:
            from ch4_region_cost import measured_view
            measured=measured_view(self.g,self.frames[-1],self.points,self.f,
                                   self.yaw,self.pitch,self.boxes)
        if repair and self.region_priority:
            held=[v['pose'][:2] for v in self.exposures]
            held.extend(self.plan_doc.goals['ABC'.index(s)].xy for s in self.queue[1:])
        return live.local.propose(dict(self.g,surface=self.points),self.frames,self.xy,
                                  self.uid,self.track,self.target,self.round+int(trial),self.t,
                                  invalid=self.invalid if repair else (),sector=select,
                                  regional=self.region_priority,held=held,measured=measured,
                                  local_floor=self.local_floor,ray_regions=self.ray_regions)

    def proposal(self,repair):
        if not repair and self.cached is not None and self.cached[:2]==(self.track,self.t):
            result=self.cached[2]
        else:
            result=self.compute(repair=repair)
        self.cached=None
        plan,grid,report=result
        if plan is not None:
            if not repair:
                self.active_window=report['sector90']['center']
                self.saved_shots=report['shots'].copy()
                self.last_check=(self.g['center'].copy(),self.headings[self.track].yaw)
            else:
                self.saved_shots[self.queue[0]]=report['shots'][self.queue[0]]
        return result

    def observe(self,i):
        box=self.boxes[i]
        a,b,c,h=rect=np.rint(box['box']).astype(int).tolist()
        if c<=a or h<=b:return False
        if self.net is None:
            self.net=Engine(self.dst,'v1')
            self.log('oa_loaded',meta=self.net.meta)
        raw=self.net.run(f'oa_{self.t:04d}_{i:02d}',self.rgb[b:h,a:c].copy())
        theta=yaw([raw[k] for k in ('azi','ele','roll')],[self.yaw,self.pitch],rect)
        q=weight(rect,float(box['score']),raw['flag']) if raw['defined'] else 0.
        state=self.headings[self.track]
        updated=state.add(self.t,self.xy,theta,q)
        self.log('axis_observation',track=self.track,index=i,box=rect,score=box['score'],
                 yaw=theta,accepted=updated,semantic=state.yaw,prediction=raw)
        return updated

    def request_round(self,info,delta):
        # Invoked after depth-consistent association and actual addition to this track.
        if not info['updated'] or self.phase!='trip':return False
        state=self.headings[self.track]
        if self.t<=state.trigger:return False
        fresh=state.fresh(self.xy,self.yaw,self.pitch)
        if not fresh:
            self.log('same_orientation_view',track=self.track)
            return self.consider(None) if self.track in self.reached else False
        if self.track not in self.reached:
            # Do not let an en-route crop cancel the first geometric acquisition.
            self.pending=(self.track,self.t,info['index'])
            return False
        return self.consider(info['index'])

    def reconsider_at_station(self):
        if self.track in self.reached:return False
        self.reached.add(self.track)
        matched=self.pending is not None and self.pending[:2]==(self.track,self.t)
        self.log('first_geometry_acquired',track=self.track,matched=matched)
        return self.consider(self.pending[2] if matched else None)

    def consider(self,index):
        state=self.headings[self.track]
        revised=self.observe(index) if index is not None else False
        if self.round>=3 or (self.round_cap and self.planned_rounds>=self.round_cap):
            return False
        center,prior=self.last_check
        new_angle=revised and (prior is None or abs(arc.turn(state.yaw-prior))>=15)
        if not new_angle and math.dist(center,self.g['center'])<.15:return False
        self.last_check=(self.g['center'].copy(),state.yaw)
        result=self.compute(trial=True)
        plan,grid,rep=result
        if plan is None or live.floor_route(grid,self.xy,plan) is None:
            self.log('axis_trial',adopt=False,why=rep.get('reason','no_plan'))
            return False
        adopt=arc.change(self.plan_doc,plan,self.saved_shots,rep['shots'])
        self.log('axis_trial',adopt=adopt,semantic=state.yaw,window=rep['sector90'])
        if adopt:self.cached=(self.track,self.t,result)
        return adopt


def install(dst,condition=None):
    os.environ.setdefault('CH4_OA_GPU',os.environ['CUDA_VISIBLE_DEVICES'])
    live.install(dst,condition,controller_type=Controller)
