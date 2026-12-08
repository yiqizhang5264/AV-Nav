"""Seek an executable action witness for remaining budget at a recorded decision."""
import argparse
import csv
import json
from pathlib import Path
import sys

import habitat_sim as hs
import numpy as np


def collect(root, refs, source, arm_dir=None, recorded_step=None):
    sys.path[:0] = [str(root / 'scripts'), str(source)]
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    from replay_full_opportunities import check_start, run_config
    from room_route_oracle import digest, geodesic
    from route_goal_oracle import plan
    from audit_route_camera import policy_xy

    with (root / 'data/episode_master_index.csv').open() as stream:
        index = {r['episode_uid']: r for r in csv.DictReader(stream)}
    results = []
    if arm_dir is not None:
        events = [json.loads(line) for line in (arm_dir / 'fork.jsonl').read_text().splitlines()]
        if events[-1].get('status') != 'natural_terminal':
            raise ValueError('The selected arm has not finished')
        tape = [r for r in events if r['event'] == 'action']
        if recorded_step is None:
            released, = [r['t'] for r in events if r['event'] == 'release']
        else:
            released = recorded_step
        if not events[0]['gate'] <= released < len(tape):
            raise ValueError('Requested state must belong to the observed live suffix')
    elif recorded_step is not None:
        raise ValueError('A recorded post-fork step requires its action tape')
    for file in sorted(refs.glob('p*.json')):
        ref = json.loads(file.read_text())
        uid, t = ref['uid'], ref['t']
        if arm_dir is not None and events[0]['uid'] != uid:
            continue
        row = index[uid]
        actions = geo.read_actions(row)
        prefix = actions[:t]
        if digest(np.asarray(prefix, dtype=np.uint8)) != ref['prefix_sha'] or 0 in prefix:
            raise ValueError(f'{uid} historical prefix mismatch')
        run, flat, config = run_config(Path(row['provenance_path']).with_name('stderr.log'))
        ep, mesh, _, groups, dataset_sha = geo.episode_geometry(row, run)
        radius = float(flat['habitat.task.measurements.success.success_distance'])
        cfg, _ = motion.create_config(hs, row, ep, mesh, run, flat)
        sim = hs.Simulator(cfg)
        try:
            if max(check_start(sim, ep)) > 1e-5:
                raise ValueError(f'{uid} initial pose mismatch')
            agent = sim.get_agent(0)
            for action in prefix:
                if action in (1, 2, 3):
                    agent.act(action)
            pos = agent.get_state().position
            if np.linalg.norm(pos - ref['root_xyz']) > 1e-5 or dataset_sha != ref['dataset_sha256']:
                raise ValueError(f'{uid} fork pose or dataset mismatch')
            if arm_dir is not None:
                if [r['applied'] for r in tape[:t]] != prefix:
                    raise ValueError('Applied prefix differs from historical actions')
                for step in tape[t:released]:
                    if step['applied'] in (1, 2, 3):
                        agent.act(step['applied'])
                pos = agent.get_state().position
                if np.linalg.norm(policy_xy(ep, pos) - tape[released]['robot_xy']) > 1e-5:
                    raise ValueError('Reconstructed frontier arrival pose differs from live log')
                prefix = [r['applied'] for r in tape[:released]]
                t = released
            at_gate = agent.get_state()
            budget = int(flat['habitat.environment.max_episode_steps']) - t
            all_views = np.concatenate([g[2] for g in groups])
            target_views, = [g[2] for g in groups if int(g[1]) == 202]
            for label, views in [('any_legal_instance', all_views), ('instance_202', target_views)]:
                agent.set_state(at_gate, reset_sensors=False)
                distance = geodesic(sim.pathfinder, pos, views)
                route, explored = plan(agent, sim.pathfinder, views, radius, budget - 1)
                phase = arm_dir.name if arm_dir else 'original_decision'
                trial = dict(uid=uid, gate=t, phase=phase, initial_xyz=pos.tolist(),
                             prefix_sha=digest(np.asarray(prefix, dtype=np.uint8)),
                             dataset_sha256=dataset_sha, config=config, target=label, remaining=budget,
                             legal_radius_m=radius, start_distance_m=distance, states_expanded=explored,
                             witness_found=route is not None)
                if route is not None:
                    for action in route:
                        agent.act(action)
                    end = agent.get_state().position
                    final_distance = geodesic(sim.pathfinder, end, views)
                    success = final_distance < radius and len(route) + 1 <= budget
                    if not success:
                        raise ValueError(f'{uid} action witness failed independent replay')
                    trial.update(actions_with_stop=route + [0], stop_t=t + len(route),
                                 unused_actions=budget - len(route) - 1,
                                 final_distance_m=final_distance, final_xyz=end.tolist())
                results.append(trial)
        finally:
            sim.close()
    if not results:
        raise ValueError('No matching case found')
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'references', 'oracle_code', 'output'):
        p.add_argument(name, type=Path)
    p.add_argument('--arm', type=Path, help='Start at the actual frontier release of a completed arm')
    p.add_argument('--step', type=int, help='Use a specific pre-action state on the selected arm')
    args = p.parse_args()
    rows = collect(args.root.resolve(), args.references.resolve(), args.oracle_code.resolve(), args.arm, args.step)
    with args.output.open('x') as stream:
        json.dump(rows, stream, indent=2, allow_nan=False)
    for item in rows:
        print(item['uid'], item['target'], item['witness_found'], item.get('stop_t'), item.get('final_distance_m'))
