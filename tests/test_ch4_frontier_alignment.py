import json
import math
import tempfile
import unittest
from pathlib import Path

from research.chapter4.frontier_alignment import attach, command


def extrinsic(x,y,yaw):
    a=math.radians(yaw);co=math.cos(a);si=math.sin(a)
    return [[si,-co,0,-si*x+co*y],[0,0,-1,0],[co,si,0,-co*x-si*y],[0,0,0,1]]


class Tensor:
    shape=(1,1)
    def __init__(self,value):self.value=value
    def fill_(self,value):self.value=value
    def item(self):return self.value
    def new_full(self,shape,value):return Tensor(value)


def classes():
    class Slam:
        def get_information_gain(self,attr,probabilities,matrices,obs_range):
            return self.gains,None,None,None,None,None
    class Base:
        def _pointnav(self,goal,stop=False):
            self._last_goal=goal;self._pointnav_policy.pointnav_prev_actions.fill_(self.proposal)
            return Tensor(self.proposal)
    class Policy(Base):
        def __init__(self):
            self._num_steps=30;self._cur_floor_index=0;self._pitch_angle=0;self._climb_stair_over=True;self._done_initializing=True;self.mode='explore';self.slam=Slam()
            self._observations_cache={'robot_xy':(1.25,0.),'robot_heading':0.};self.proposal=1
            self._pointnav_policy=type('Recurrent',(),{})();self._pointnav_policy.pointnav_prev_actions=Tensor(0)
            self._last_goal=(0.,0.);self.candidates=((0.,2.),(1.,0.));self.selection=1;self.slam.gains=[1,2,0,0,1,7,2,0];self.fallback=False
        def _get_max_information_gain(self,observation,frontiers):
            angles=[0.,90.,270.,180.]; matrices=[extrinsic(*q,a) for q in frontiers for a in angles]
            values=self.slam.get_information_gain(None,None,matrices,None)[0];entries={}
            for i,point in enumerate(frontiers):
                vals=values[4*i:4*i+4];best=max(vals);entries[point]=[best,None,None,math.radians(angles[vals.index(best)])]
            point=frontiers[self.selection];return point,entries[point][0],entries
        def _explore(self,obs):
            if self.fallback:return Tensor(1)
            point,_,self.gain_dict=self._get_max_information_gain(obs,self.candidates)
            a=self._pointnav(point,stop=False)
            if a.item()==0:a.fill_(1)
            return a
    return Policy,Base,Slam


class TestFrontierAblation(unittest.TestCase):
    def test_shadow_and_alignment_share_native_observations_and_ranking(self):
        with tempfile.TemporaryDirectory() as tmp:
            for arm,expected in [('shadow',1),('align',2)]:
                policy,base,slam=classes();path=Path(tmp)/arm;attach(policy,base,slam,arm,path);p=policy()
                self.assertEqual(p._explore({}).item(),expected);self.assertEqual(p._last_goal,(1.,0.));self.assertEqual(p._pointnav_policy.pointnav_prev_actions.item(),expected)
                row=json.loads(path.read_text().splitlines()[-1]);self.assertEqual(row['scored']['scores'],[1.,7.,2.,0.]);self.assertEqual(row['scored']['yaw'],90.)
                self.assertEqual(row['native'],1);self.assertEqual(row['proposed'],2)
                p._num_steps+=1;p.mode='navigate';p.proposal=1;self.assertEqual(p._pointnav((1.2,0),stop=True).item(),1);self.assertEqual(len(path.read_text().splitlines()),2)

    def test_skip_stale_frame_ties_and_native_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy,base,slam=classes();path=Path(tmp)/'trace';attach(policy,base,slam,'align',path);p=policy()
            p.slam.gains[5]=2;self.assertEqual(p._explore({}).item(),1);self.assertEqual(json.loads(path.read_text().splitlines()[-1])['reason'],'gain_tie')
            p._num_steps+=1;p.fallback=True;p.gain_dict={(1.,0.):[9,0,0,math.pi/2]};self.assertEqual(p._explore({}).item(),1);self.assertEqual(json.loads(path.read_text().splitlines()[-1])['reason'],'no_fresh_selected_station')
            p._num_steps+=1;p.fallback=False;p.proposal=0;self.assertEqual(p._explore({}).item(),1);self.assertEqual(json.loads(path.read_text().splitlines()[-1])['reason'],'native_stop_or_fallback')

    def test_feedback_floor_proximity_and_integer_budget(self):
        args=dict(step=11,floor=0,station=(0.,0.),pose=(.1,0.),heading=-120.,yaw=0.,turn=30.,budget=500,radius=.5)
        v,a,r=command(None,**args);self.assertEqual((a,r),(2,'correct_yaw'))
        args.update(step=12,heading=-90.);v,a,r=command(v,**args);self.assertEqual(a,2)
        args.update(step=13);v,a,r=command(v,**args);self.assertEqual(r,'no_observed_turn_progress')
        args.update(step=14,floor=1,yaw=180.,heading=-160.);v,a,r=command(v,**args);self.assertEqual(a,3)
        args.update(step=15,heading=175.);v,a,r=command(v,**args);self.assertEqual(r,'aligned')
        args.update(step=499,floor=2,heading=100.);self.assertEqual(command(v,**args)[2],'insufficient_observation_budget')
        args.update(pose=(1.,0.));self.assertEqual(command(v,**args)[2],'outside_station')

    def test_mid_visit_bearing_change_releases(self):
        args=dict(step=1,floor=0,station=(0.,0.),pose=(.25,0.),heading=0.,yaw=90.,turn=30.,budget=500,radius=.5)
        v,a,r=command(None,**args);args.update(step=2,heading=30.,yaw=270.)
        self.assertEqual(command(v,**args)[2],'winner_changed_in_visit')
