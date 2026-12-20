"""Conditional Habitat-Lab branch at a recorded first station.

Replay to the pre-action observation. Test the original multi-stop plan with a
byte-identical single-image receipt and run only the live authorized docking
branch. This cannot estimate natural trigger rates or replace a from-reset run.
"""
import argparse
from dataclasses import replace
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import random

import numpy as np

import ch4_evidence as active
import ch4_guard_check as rebuild
from ch4_assoc_env import Lab, check, digest, load, save, setup, sha
from ch4_assoc_review import MODEL
from ch4_assoc_run import nav
from ch4_guard_rebuild import camera
from ch4_sector_live import shot_data


class BranchEnd(Exception):
    """The next decision belongs to another branch, not an authorized approach."""


class Branch(active.Controller):
    def finish(self, reason):
        self.log('branch_end', reason=reason)
        raise BranchEnd(reason)

    def failure(self, reason):
        self.finish('station_' + reason)

    def reconsider_at_station(self):
        self.finish('no_early_confirmation')

    def observe(self, i):
        self.finish('orientation_outside_branch')


def restore(a, c):
    path = a.run/'active/events.jsonl'
    archive = load(a.frames/'rebuild.json')
    check(digest(path) == archive['input_sha'] and not archive['mask_differences'], 'reconstruction')
    events = []
    with path.open() as log:
        for e in map(json.loads, log):
            check(e['t'] <= a.t, 'no station at fork')
            events.append(e)
            if e['t'] == a.t and e['event'] == 'exposure':
                break  # Later events at this very step can already change the round.
    shot = events[-1]
    check(shot['event'] == 'exposure' and shot['t'] == a.t, 'missing exposure')
    trigger = next(x for x in reversed(events) if x['event'] == 'trigger')
    c.begin = c.t = trigger['t']
    section = [v for v in events if v['t'] >= c.begin]
    def rows(event):
        return [v for v in section if v['event'] == event]
    check(len(rows('exposure')) == 1 and not rows('return_to_native') and
          not rows('station_failure'), 'requires first unmodified station')
    order, = rows('station_order')
    proposal, = rows('proposal')
    epoch, = rows('round')
    plan = rebuild.make_plan(proposal['plan'])
    plan = replace(plan, groups=tuple(plan.groups), representatives=tuple(plan.representatives))
    check(plan.key == order['plan_key'] and plan.uid == c.uid and plan.track_id == trigger['track']
          and len(order['queue']) > 1 and order['queue'][0] == shot['slot'], 'original plan')
    hashes = {r['t']: r['sha256'] for r in archive['frames']}
    @lru_cache(maxsize=20)
    def frame(t):
        f = a.frames/f't{t}.npz'
        check(t <= a.t and digest(f) == hashes[t], 'camera hash')
        return rebuild.Camera(f)
    # The marker closes the historical reader without supplying later decisions.
    history = rebuild.history(a.run, frame, section + [dict(event='return_to_native', t=a.t)], a.out)[c.begin]
    c.g, c.points = history['g'], history['points']
    c.floor, c.track, c.round, c.target = object(), trigger['track'], plan.round_id, plan.target
    c.lineage = set(map(tuple, trigger['lineage']))
    c.available = min(epoch['budget'], 96, 499-c.begin)
    obs = [e for e in events if e['event'] == 'obs']
    check([o['t'] for o in obs] == list(range(a.t+1)), 'missing odometry')
    start = max([0] + [i for i in range(1, len(obs)) if obs[i]['floor'] != obs[i-1]['floor']])
    check(start <= c.begin and a.t-c.begin < c.available, 'floor or budget')
    c.frames = [frame(i).frame for i in range(start, c.begin+1)]
    c.f, c.boxes = frame(c.begin).f, frame(c.begin).boxes
    c.trigger_geometry = active.trigger_view(c)
    c.frames.extend(frame(i).frame for i in range(c.begin+1, a.t+1))
    c.t, c.xy, c.rgb, c.boxes = a.t, c.frames[-1][0][:2], frame(a.t).rgb, frame(a.t).boxes
    c.yaw, c.pitch = obs[-1]['yaw'], obs[-1]['pitch']
    c.phase, c.attempt, c.single_plan, c.plan_doc = 'trip', 1, None, plan
    c.station_order, c.queue = tuple(order['queue']), list(order['queue'])
    c.exposures, c.failed_poses, c.waypoints, c.visited = [], [], [], {}
    c.mode = load(a.run/'birth.json')['parameters']['CH4_FRAMING']
    photo = digest(a.run/'active'/(shot['name']+'.png'))
    check(sha(shot_data(c.rgb)) == photo, 'wrong station photo')
    def submit(raw):
        receipt = load(a.receipt)
        check(receipt['kind'] == 'active_single' and receipt['images'] == [photo] and
              receipt['request_sha'] == sha(raw), 'receipt does not bind exact request')
        save(a.out/'qwen.json', dict(receipt_sha=digest(a.receipt), **receipt))
        return receipt['reply']
    c.sender = submit
    c.log('restore', track=c.track, plan=plan, queue=c.queue, trigger_t=c.begin, floor_start=start,
          budget=c.available, source_sha=archive['input_sha'], native_cloud=obs[-1]['native_cloud'])


def run(a):
    setup(a.root, a.run, a.out)
    import torch
    from vlfm.utils.geometry_utils import xyz_yaw_pitch_roll_to_extrinsic as transform
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.backends.cudnn.deterministic = True
    os.environ.update(OPENAI_BASE_URL='', BELIEFMAPNAV_LLM_MODEL=MODEL)
    c = Branch(a.out)
    lab = None
    try:
        restore(a, c)
        lab = Lab(a.run, a.out)
        origin_z = float(lab.obs['gps'][1])
        lab.replay(a.t)
        for k in ('rgb','depth','gps','compass'):
            v = lab.obs[k][None]
            check(sha(str((v.dtype.str,v.shape)).encode()+v.tobytes()) == lab.records[a.t]['pre'][k], k)
        prefix_path = lab.path
        c.policy, model = nav(a.run/'workspace', lab.cfg.habitat_baselines.rl.policy, c, True)
        save(a.out/'settings.json', dict(fork=a.t, pointnav=model, pointnav_reset=True, seed=0,
            gpu=torch.cuda.get_device_name(), torch=torch.__version__, receipt_sha=digest(a.receipt),
            controller_sha=digest(active.__file__), prefix_actions_sha=sha(bytes(lab.actions))))
        reason = 'episode_over'
        while not lab.env.episode_over:
            c.t = len(lab.actions)
            y, _, x = lab.obs['gps']
            c.xy = np.array([-x,-y], float)
            c.yaw = math.degrees(float(lab.obs['compass'].item()))
            c.rgb = np.ascontiguousarray(lab.obs['rgb'])
            fr = camera(lab.obs, dict(xy=c.xy, yaw=c.yaw, pitch=c.pitch), origin_z, transform)
            if c.t == a.t:
                check(all(np.array_equal(x,y) for x,y in zip(fr,c.frames[-1])), 'fork RGB-D pose')
            else:
                c.frames.append(fr)
                c.boxes = []
            c.policy._observations_cache = dict(robot_xy=c.xy, robot_heading=math.radians(c.yaw),
                nav_depth=torch.from_numpy(lab.obs['depth'][None]).cuda())
            try:
                action = c.advance()
            except BranchEnd as end:
                reason = str(end)
                break
            check(c.phase == 'dock' and not c.queue and c.authorized and
                  c.accepted == (c.track,c.plan_doc.key,c.round), 'unauthorized action')
            action = int(action)
            if action == 0:
                check(c.policy._called_stop, 'unauthorized STOP')
                (a.out/'stop.png').write_bytes(shot_data(c.rgb))
                np.savez_compressed(a.out/'stop_inputs.npz', pose=fr[0], axes=fr[1], depth=fr[2],
                                    historical=c.points, shared=c.shared, f=c.f)
                reason = 'stop'
            hit = lab.execute(action, c.phase)
            c.log('executed', action=action, hit=hit, xy=c.xy, yaw=c.yaw, pitch=c.pitch)
            c.pitch += {4:30, 5:-30}.get(action, 0)
            if hit:
                reason = 'collision'
                break
        result = lab.report()
        result.update(diagnostic=True, fork=a.t, verified_at=c.verification_t, reason=reason,
                      uid=c.uid, branch_actions=lab.actions[a.t:], branch_m=lab.path-prefix_path,
                      branch_collisions=[t for t in lab.collisions if t>=a.t])
        save(a.out/'result.json', result)
        print(reason, result['branch_actions'], result['metrics'], flush=True)
    except Exception as exc:
        save(a.out/'failure.json', dict(t=c.t, error=repr(exc)))
        raise
    finally:
        c.close()
        if lab is not None:
            lab.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root','run','frames','receipt','out'):
        parser.add_argument(name, type=lambda p: Path(p).resolve())
    parser.add_argument('--t', type=int, required=True)
    run(parser.parse_args())
