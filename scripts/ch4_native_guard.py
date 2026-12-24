"""Give the native approach priority over *starting* a new observation trip.

Called after the current sensor/map updates but before the native action branch.
The prior mode alone lags by a step. Preview the current object goal on a
shallow copy because ObjectPointCloudMap.get_best_object writes last_target_coord.
The native policy remains the sole writer of its goal, counters and STOP flag.
"""
from collections import deque
from copy import copy
import math

import numpy as np


def _retirement(policy, xy, goal):
    """Explain a pending native reset without implementing the reset here."""
    # Same floating-point comparisons as BaseObjectNavPolicy.act (c9800d0).
    g = np.asarray(goal, dtype=np.float32)
    bad = policy.invalied_navigation_goal
    if len(bad):
        avoid = np.atleast_2d(np.asarray(bad, dtype=np.float32))
        if np.min(np.linalg.norm(avoid - g, axis=1)) < 2.0:
            return 'invalid_region'
        if policy._try_to_navigate_step > 80:
            return 'attempt_limit'
    old = policy._last_object_goal
    n = 0 if old is None or np.linalg.norm(g - old) > .2 else policy.navigation_steps
    if policy.mode == 'navigate' and np.linalg.norm(g - np.asarray(xy, dtype=np.float32)) < 2.0:
        n += 1
    return 'near_limit' if n > 20 else None


def protect_native(controller):
    """Return True to pass this action, including yaw and pitch, to native."""
    c = controller
    p = c.policy
    if (c.phase != 'native' or not p._climb_stair_over
            or p._obstacle_map._look_for_downstair_flag or not p._done_initializing
            or not p._object_map.has_object(p._target_object)):
        c._approach_trace = None
        return False

    xy = p._observations_cache['robot_xy']
    obj = copy(p._object_map)
    goal = obj.get_best_object(p._target_object, xy)
    if goal is None or not np.isfinite(goal[:2]).all():
        c._approach_trace = None
        return False
    goal = goal[:2]
    # Match the existing short-lived native semantic veto in sector_live.install.
    # Review-only negatives never enter this list.
    if any(math.dist(center, goal) < .45 and c.t - step < 20 for center, step in c.negative):
        c._approach_trace = None
        return False

    # Compare poses to the SAME current surface point. A changing closest
    # point by itself must not count as progress. 20 cm is the native goal reset
    # distance. This short history is diagnostic and cannot revoke an approach
    # during turns, temporary stalls or detours.
    key = (id(p._object_map), id(p._obstacle_map), p._target_object)
    trace = getattr(c, '_approach_trace', None)
    if (trace is None or trace[0] != key or trace[2][-1][0] != c.t - 1
            or math.dist(goal, trace[1]) > .2):
        trace = (key, tuple(goal), deque(maxlen=6))
    poses = trace[2]
    poses.append((c.t, tuple(xy)))
    distance = math.dist(xy, goal)
    progress = math.dist(poses[0][1], goal) - distance if len(poses) > 1 else None
    retiring = _retirement(p, xy, goal)
    c._approach_trace = trace if retiring is None else None
    # The native branch must actually run to clear an expired/rejected goal.
    # Returning an active turn here would postpone the reset indefinitely.
    c.relax = False
    c.log('native_guard', target=p._target_object, goal=goal, previous_mode=p.mode,
          reason=retiring or 'approach', floor=p._cur_floor_index, distance_m=distance,
          from_t=poses[0][0], progress_m=progress, has_box=bool(c.boxes))
    return True
