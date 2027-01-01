"""Same-frame transfer from an active observation to an actionable native goal.

This arm differs from the naming policy only in the arbitration of an ongoing
trip. No extra inference, resampling, change to target selection or STOP.
"""
from copy import copy
from functools import wraps
import math

import numpy as np
from scipy.spatial import cKDTree

import ch4_name_live as parent
from ch4_evidence import compress
from ch4_native_guard import _retirement, protect_native
from ch4_reconcile import install as register

# Keep the existing measured-surface resolution and support conventions.
MIN_CELLS = 24
GOAL_TOLERANCE = .08
INTERRUPTIBLE = ('plan', 'trip', 'repair')


def capture(update):
    """Get a receipt from the actual native append, before update_explored.

    A positive VQA response does not imply insertion. An offset mask, invalid
    depth, DBSCAN rejection, or a near-range filter can result in no write.
    """
    @wraps(update)
    def observed(p, *args, **kw):
        receipts = p._interrupt_writes = []
        obj = p._object_map
        original = obj.update_map
        had_override = 'update_map' in vars(obj)

        @wraps(original)
        def append(object_name, depth_img, object_mask, *a, **kwargs):
            before = len(obj.clouds.get(object_name, ()))
            out = original(object_name, depth_img, object_mask, *a, **kwargs)
            cloud = obj.clouds.get(object_name, ())
            if object_name == p._target_object and len(cloud) > before:
                receipts.append((obj, object_name, np.asarray(object_mask) > 0,
                                 cloud[before:].copy()))
            return out

        obj.update_map = append
        try:
            return update(p, *args, **kw)
        finally:
            if had_override:
                obj.update_map = original
            else:
                del obj.update_map
    return observed


def measured(rows):
    return rows[(rows[:, 3] == 1) & np.isfinite(rows[:, :3]).all(axis=1), :3]


def assess(c):
    """Require one unique, current, affirmative surface supporting the preview."""
    details = dict(allow=False)
    def reject(reason):
        return dict(details, reason=reason)

    if c.phase not in INTERRUPTIBLE:
        return reject('not_observing')
    p = c.policy
    if (not p._done_initializing or not p._climb_stair_over
            or p._obstacle_map is not c.floor or p._obstacle_map._look_for_downstair_flag):
        return reject('native_unavailable')
    if c._pending_reconciliation is not None:
        return reject('unresolved_contradiction')
    current = [r for r in c.bank if r['t'] == c.t]
    yes = [r for r in current if r['vote'] == 'yes']
    if not yes:
        return reject('no_bound_yes')
    m, name = p._object_map, p._target_object
    if not m.has_object(name):
        return reject('no_cloud')
    xy = p._observations_cache['robot_xy']
    goal = copy(m).get_best_object(name, xy)
    if goal is None or not np.isfinite(goal[:2]).all():
        return reject('no_goal')
    goal = np.asarray(goal[:2])
    details.update(goal=goal, distance_m=math.dist(xy, goal))
    if any(math.dist(center, goal) < .45 and c.t-step < 20 for center, step in c.negative):
        return reject('semantic_veto')
    retiring = _retirement(p, xy, goal)
    if retiring:
        return reject(retiring)

    live = measured(m.get_target_cloud(name))
    details['reliable_points'] = len(live)
    if not len(live):
        return reject('no_reliable_depth')
    tree = cKDTree(live)
    matches = []
    details['support'] = []
    for row in yes:
        idx = row['idx']
        if not 0 <= idx < len(c.boxes) or any(
                r['idx'] == idx and r['vote'] != 'yes' for r in current):
            continue
        mask = c.boxes[idx]['mask']
        # answers() has already checked uniqueness by annotated-image digest.
        if sum(np.array_equal(mask,b['mask']) for b in c.boxes) != 1:
            continue
        writes = [xyz for owner, label, other, xyz in getattr(p, '_interrupt_writes', ())
                  if owner is m and label == name and np.array_equal(mask, other)]
        if len(writes) != 1:
            continue
        xyz = measured(writes[0])
        kept = xyz[tree.query(xyz)[0] < 1.e-7]
        n = len(compress(kept))
        distance = float(np.min(np.linalg.norm(kept[:, :2]-goal, axis=1))) if len(kept) else None
        details['support'].append(dict(idx=idx, appended=len(writes[0]), retained=len(kept),
                                       cells=n, goal_offset_m=distance))
        if n >= MIN_CELLS and distance <= GOAL_TOLERANCE:
            matches.append(idx)
    if len(matches) != 1:
        return reject('ambiguous_surface' if matches else 'unsupported_goal')
    return dict(details, allow=True, reason='verified_native_surface', idx=matches[0])


class Controller(parent.Controller):
    def decide(self):
        # Reconcile has bound the current VQA replies, but no trip action has
        # been selected. A genuine new target need not be the old trip object.
        if self.phase in INTERRUPTIBLE and (getattr(self.policy, '_interrupt_writes', ()) or
                                             any(r['t']==self.t for r in self.bank)):
            decision = assess(self)
            self.log('interrupt_check', track=self.track, **decision)
            if decision['allow']:
                self.log('observation_interrupt', track=self.track, goal=decision['goal'],
                         previous_center=self.g['center'], idx=decision['idx'])
                # Archive the spent review round. Discard the optional leveling
                # action so native navigation owns yaw/pitch on this same step.
                self.finish('verified_native_surface')
                self.relax = False
                protect_native(self)
                return None
        return super().decide()


def install(dst):
    from vlfm.policy.base_objectnav_policy import BaseObjectNavPolicy as B
    B._update_object_map = capture(B._update_object_map)
    register(dst, use_latest=True, controller_type=Controller)
