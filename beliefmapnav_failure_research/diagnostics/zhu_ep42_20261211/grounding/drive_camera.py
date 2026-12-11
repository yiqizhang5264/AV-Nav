"""Drive a same-floor camera pose through native discrete controls and odometry.

This conditional controller follows a local straight segment to the camera
footprint, then aligns yaw from live feedback. It never sends episode STOP.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys


def delta_degrees(target, measured):
    return (target - measured + 180) % 360 - 180


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--views", type=Path, required=True)
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--id", default="all", help="One named ground action, or all for paired tests")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    r = a.root
    runtime = r / "experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json"
    sys.path[:] = [str(r / "checkout/beliefmapnav_failure_research/scripts"),
                   *filter(None, json.loads(runtime.read_bytes())["paths"])]
    import habitat_sim as hs
    import numpy as np
    import probe_action_geometry as geometry
    import probe_habitat_motion as motion
    from runtime_summary import extract_config

    view = json.loads(a.views.read_bytes())
    source = next(v for v in view if v["name"] == "history_262")
    pose_set = json.loads(a.candidates.read_bytes())
    idx = next(x for x in geometry.read_csv(r / "data/episode_master_index.csv")
               if x["episode_uid"] == pose_set["source_uid"])
    k = Path(idx["provenance_path"]).with_name("stderr.log")
    run, flat = geometry.settings(k), extract_config(k)[0]
    ep, mesh, _, _, dset_sha = geometry.episode_geometry(idx, run)
    assert hs.__version__.split("+")[0] == "0.2.5"
    prefix = geometry.read_actions(idx)[:262]
    sim_cfg, _ = motion.create_config(hs, idx, ep, mesh, run, flat)
    sim = hs.Simulator(sim_cfg)

    # For each pose, use ONLY the initial scan color/depth-free anchor and
    # prospective camera pose. Recorded branch end poses are QA only below.
    def h(state):
        q = state.rotation
        physical_yaw = 2*math.atan2(q.y, q.w)
        return math.degrees(math.atan2(-math.sin(physical_yaw), math.cos(physical_yaw)))

    mount = np.asarray(source["camera_position"]) - source["world_position"]
    try:
        agent = sim.get_agent(0)
        outcomes = []
        for c in pose_set["candidates"]:
            if a.id not in ("all",c["name"]):
                continue
            motion.run_motion(sim, ep, prefix)
            target = np.asarray(c["body_world_xyz_m"])
            term_heading = c["world_heading_deg_from_minus_z_toward_plus_x"]
            error_anchor = float(np.linalg.norm(agent.get_state().position - source["world_position"]))
            if error_anchor > .001:
                raise ValueError("t262 prefix registration differs")
            steps = []
            term = "action_cap"
            for step in range(28):
                st = agent.get_state()
                pos = st.position
                dx, _, dz = target - pos
                error = math.hypot(dx,dz)
                stage = "position" if error > .015 else "final_yaw"
                target_h = math.degrees(math.atan2(dx,-dz)) if stage == "position" else term_heading
                h_error = delta_degrees(target_h, h(st))
                if stage == "final_yaw" and abs(h_error) <= .02:
                    term = "observation_pose_reached"
                    break
                if abs(h_error) > 15.001:
                    # Consistent positive turn for both representations of the antipode.
                    ac = 3 if h_error > 0 or abs(abs(h_error)-180) < .001 else 2
                elif stage == "position":
                    ac = 1
                else:
                    term = "unrepresentable_terminal_heading"
                    break
                collision = bool(agent.act(ac))
                travel = float(np.linalg.norm(agent.get_state().position - pos))
                steps.append(dict(step=step,stage=stage,position_before=pos.tolist(),
                                  heading_before_deg=h(st),h_error_deg=h_error,
                                  position_error_before_m=error,action=ac,travel_m=travel,collision=collision))
                if ac==1 and travel < .001:
                    term="blocked_on_direct_segment"
                    break
            end = agent.get_state()
            end_cam = end.position + mount
            after = float(np.linalg.norm(end_cam-c["camera_world_xyz_m"]))
            hdiff = abs(delta_degrees(term_heading,h(end)))
            old = next(v for v in view if v["name"]==c["name"])
            outcomes.append(dict(name=c["name"], command_count=len(steps), termination=term,
                episode_STOP_count=0, navpoint_body_world_m=target.tolist(), goal_episode_forward_left_m=c["body_episode_forward_left_m"],
                camera_requested_world_m=c["camera_world_xyz_m"], camera_achieved_world_m=end_cam.tolist(),
                h_requested_deg=term_heading,h_achieved_deg=h(end),terminal_yaw_error_deg=hdiff,
                camera_position_error_m=after, anchor_error_m=error_anchor, steps=steps,
                terminal_difference_from_archived_view_m=float(np.linalg.norm(end_cam-old["camera_position"]))))
        if not outcomes:
            raise ValueError("No named candidate")
        with a.out.open("x") as f:
            json.dump(dict(uid=pose_set["source_uid"], dataset_sha256=dset_sha, step=262,
                      candidate_sha256=hashlib.sha256(a.candidates.read_bytes()).hexdigest(),
                      actuator="Habitat native 0.25 m, 30 degrees, no sliding, no episode STOP. Feedback uses robot position and heading (ideal odometry) plus camera pose goal only. No scene truth or future images for steering.",
                      controller="Single local straight segment then align absolute yaw. Block terminates this test; there is no global detour planning.",
                      result=outcomes),f,indent=2,allow_nan=False)
        print([(v["name"],v["termination"],v["command_count"],round(v["camera_position_error_m"],4)) for v in outcomes])
    finally:
        sim.close()


if __name__ == "__main__":
    main()
