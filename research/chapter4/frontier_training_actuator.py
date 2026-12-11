"""Sensorless train-scene actuator check using native camera extrinsics and compass."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import habitat_sim
import numpy as np
from habitat.tasks.nav.nav import HeadingSensor
from habitat.utils.geometry_utils import quaternion_from_coeff

from frontier_alignment import command,delta_deg


def main():
    ap=argparse.ArgumentParser();ap.add_argument('manifest',type=Path);ap.add_argument('deployed',type=Path);ap.add_argument('out',type=Path);a=ap.parse_args();sys.path.insert(0,str(a.deployed));from vlfm.utils.geometry_utils import xyz_yaw_to_extrinsic,xyz_yaw_pitch_roll_to_extrinsic
    data=json.loads(a.manifest.read_text());first={}
    for row in data['pilot']:
        if row['fold']=='fit':first.setdefault(row['scene'],row)
    inventory={x['scene']:x for x in data['inventory']}; rows=[]
    for scene,row in first.items():
        asset=inventory[scene];simcfg=habitat_sim.SimulatorConfiguration();simcfg.scene_id=asset['assets']['visual']['path'];simcfg.scene_dataset_config_file=asset['scene_config']['path'];simcfg.create_renderer=False;simcfg.enable_physics=False;simcfg.load_semantic_mesh=False
        acfg=habitat_sim.agent.AgentConfiguration();acfg.sensor_specifications=[]
        for name in ('turn_left','turn_right'):
            acfg.action_space[name]=habitat_sim.agent.ActionSpec(name,habitat_sim.agent.ActuationSpec(amount=30.))
        sim=habitat_sim.Simulator(habitat_sim.Configuration(simcfg,[acfg])); original=quaternion_from_coeff(row['start_rotation']); agent=sim.get_agent(0)
        for start_left in (0,1,3,7):
            for target in (0.,90.,270.,180.):
                state=habitat_sim.AgentState();state.position=np.array(row['start_position'],dtype=np.float32);state.rotation=original;agent.set_state(state)
                for k in range(start_left):sim.step('turn_left')
                initial=np.array(agent.get_state().position);visit=None; actions=[];angles=[];cross_errors=[]
                for step in range(8):
                    observed=HeadingSensor._quat_to_xy_heading(None,agent.get_state().rotation.inverse()*original)[0];heading=math.degrees(float(observed));angles.append(heading)
                    candidate=xyz_yaw_to_extrinsic(np.array([.15,0.,1.]),math.radians(target));actual=xyz_yaw_pitch_roll_to_extrinsic(np.array([0.,0.,1.]),float(observed),0.,0.)
                    # Native scorer and native level sensing use row 2 of the world-to-camera
                    # extrinsic as the optical-forward unit vector in the episode frame.
                    axes=[math.degrees(math.atan2(float(m[2,1]),float(m[2,0]))) for m in (candidate,actual)];cross_errors.append(max(abs(delta_deg(axes[0],target)),abs(delta_deg(axes[1],heading))))
                    visit,action,reason=command(visit,step=step,floor=0,station=(.15,0.),pose=(0.,0.),heading=heading,yaw=target,turn=30.,budget=500,radius=.5)
                    if action is None:break
                    actions.append(action);sim.step('turn_left' if action==2 else 'turn_right')
                rows.append(dict(scene=scene,row_sha256=row['row_sha256'],initial_left_steps=start_left,target=target,actions=actions,observed_headings=angles,max_extrinsic_heading_error=max(cross_errors),final_angle_error=abs(delta_deg(target,angles[-1])),body_shift_m=float(np.linalg.norm(agent.get_state().position-initial)),reason=reason))
        sim.close()
    with a.out.open('x') as f:json.dump(dict(context='Sensorless Habitat-Sim actuation on frozen fit starts with synthetic local station/yaw. No frontier selection or target detection measured.',scene_count=len(first),manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),deployed_geometry_sha256=hashlib.sha256((a.deployed/'vlfm/utils/geometry_utils.py').read_bytes()).hexdigest(),rows=rows),f,indent=2)


if __name__=='__main__':main()
