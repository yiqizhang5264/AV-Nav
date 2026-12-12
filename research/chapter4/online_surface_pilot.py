"""Natural first-opportunity pilot for turning toward recent measured target surfaces."""
from collections import deque
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
import json
import math
from pathlib import Path
import sys

import numpy as np


ARMS = ("memory_pilot_shadow", "memory_pilot_latest", "memory_pilot_spatial", "memory_pilot_opposite_one")
WINDOW = 12
TURN = 30.0
MAX_TURNS = 3


def wrap(angle):
    return (angle + 180) % 360 - 180


def measured_point(raw, mask, transform, near, far, fx, fy):
    """A representative measured ray in the deployment's forward-left-up frame."""
    valid = mask & np.isfinite(raw) & (raw > 0) & (raw < 1)
    y, x = np.nonzero(valid)
    if len(x) < 24:
        return None
    support = len(x) / max(1, np.count_nonzero(mask))
    index = np.linspace(0, len(x) - 1, min(2048, len(x)), dtype=int)
    y, x = y[index], x[index]
    z = near + (far - near) * raw[y, x]
    height, width = mask.shape
    local = np.column_stack((z, -(x - width / 2) * z / fx, -(y - height / 2) * z / fy))
    world = local @ transform[:3, :3].T + transform[:3, 3]
    centre = np.median(world, axis=0)
    representative = world[np.argmin(np.linalg.norm(world - centre, axis=1))]
    return representative.tolist(), float(support)


def choose(cues, xy, yaw, limit):
    """Positive turn is counterclockwise (native LEFT). All values use past data."""
    def bearing(cue):
        dx, dy = np.asarray(cue["xyz"][:2]) - xy
        return wrap(math.degrees(math.atan2(dy, dx)) - yaw)

    angle = bearing(cues[-1])
    latest = 0 if abs(angle) <= TURN / 2 else int(math.copysign(
        min(limit, math.floor(abs(angle) / TURN + 0.5)), angle))
    by_pose = {}
    for cue in cues:
        key = (*[round(v / .25) for v in cue["eye"]], round(cue["yaw"] / TURN) % 12)
        weight = cue["score"] * cue["support"]
        if key not in by_pose or weight > by_pose[key][0]:
            by_pose[key] = (weight, bearing(cue))
    utilities = {}
    for k in range(-limit, limit + 1):
        value = 0.0
        for weight, theta in by_pose.values():
            offset = abs(wrap(theta - TURN * k))
            if offset < 79 / 2:
                value += weight * math.cos(math.radians(offset * 90 / (79 / 2))) ** 2
        utilities[k] = value
    spatial = min(utilities, key=lambda k: (-utilities[k], abs(k), k))
    return latest, spatial


@dataclass
class State:
    history: deque = field(default_factory=deque)
    used: bool = False
    remaining: int = 0
    expected: tuple = ()
    last_step: int = -1
    floor: int = -1
    visible_now: bool = False
    measured_step: int = -1


def install(arm, dst, cap):
    if arm not in ARMS or cap < 1:
        raise ValueError("Unknown surface pilot configuration")
    from vlfm.policy.base_objectnav_policy import BaseObjectNavPolicy as Base
    from vlfm.policy.habitat_policies import HabitatMixin
    from vlfm.policy.itm_policy import BaseITMPolicy as ITM
    from vlfm.vlm.sam import MobileSAMClient
    from vlfm.vlm.yolov7 import YOLOv7Client

    trace = Path(dst) / "ch4_surface_memory.jsonl"
    trace.touch(exist_ok=False)
    frame = ContextVar("ch4_surface_pilot_frame", default=None)

    def emit(event, t, **values):
        with trace.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(event=event, t=t, **values), allow_nan=False) + "\n")

    emit("install", -1, arm=arm, budget=cap, max_age=WINDOW, max_turns=1 if arm=="memory_pilot_opposite_one" else MAX_TURNS,
         opportunity="first nonzero reorientation at a normal frontier with no current target box",
         physical_turn_degrees=TURN)

    def state(policy):
        if not hasattr(policy, "_ch4_surface_pilot_state"):
            policy._ch4_surface_pilot_state = State()
        return policy._ch4_surface_pilot_state

    native_reset = Base._reset

    @wraps(native_reset)
    def reset(policy, *args, **kwargs):
        result = native_reset(policy, *args, **kwargs)
        policy._ch4_surface_pilot_state = State()
        return result

    native_cache = HabitatMixin._cache_observations

    @wraps(native_cache)
    def cache(policy, observations):
        if not policy._observations_cache:
            # Preserve the sensor values before the deployment's filter_depth call.
            d = observations["depth"][0].detach().cpu().numpy()
            policy._ch4_surface_raw_depth = d.reshape(d.shape[:2]).copy()
        return native_cache(policy, observations)

    native_yolo = YOLOv7Client.predict

    @wraps(native_yolo)
    def yolo(client, image, *args, **kwargs):
        result = native_yolo(client, image, *args, **kwargs)
        context = frame.get()
        if context is not None and image is context["rgb"]:
            labels = context["labels"]
            target = [(float(score), box.tolist()) for box, score, label
                      in zip(result.boxes, result.logits, result.phrases) if label in labels]
            if target:
                score, box = max(target, key=lambda item: item[0])
                h, w = image.shape[:2]
                context["top"] = (score, np.asarray(box) * [w, h, w, h])
        return result

    native_mask = MobileSAMClient.segment_bbox

    @wraps(native_mask)
    def mask(client, image, bbox):
        result = native_mask(client, image, bbox)
        context = frame.get()
        if context is not None and context["top"] is not None:
            if np.allclose(context["top"][1], bbox, atol=.001, rtol=0):
                if image is context["rgb"] or np.array_equal(image, context["rgb"]):
                    context["mask"] = np.asarray(result, dtype=bool).copy()
        return result

    native_map = Base._update_object_map

    @wraps(native_map)
    def observe(policy, rgb, depth, transform, near, far, fx, fy):
        s = state(policy)
        t, floor = int(policy._num_steps), int(policy._cur_floor_index)
        context = dict(rgb=rgb, labels=set(policy._target_object.split("|")), top=None, mask=None)
        token = frame.set(context)
        try:
            detections = native_map(policy, rgb, depth, transform, near, far, fx, fy)
        finally:
            frame.reset(token)
        if floor != s.floor:
            s.history.clear()
            s.remaining = 0
        s.floor = floor
        while s.history and s.history[0]["t"] < t - WINDOW:
            s.history.popleft()
        s.measured_step = t
        s.visible_now = context["top"] is not None or detections.num_detections > 0
        if s.remaining and (s.visible_now or s.last_step != t - 1):
            emit("release", t, reason="new_box" if s.visible_now else "native_takeover")
            s.remaining = 0
        if context["top"] is None or s.used:
            return detections
        score, bounds = context["top"]
        target_mask = context["mask"]
        extra = target_mask is None
        if extra:
            target_mask = np.asarray(native_mask(policy._mobile_sam, rgb, bounds.tolist()), dtype=bool)
        raw = policy._ch4_surface_raw_depth
        if raw.shape != target_mask.shape:
            raise ValueError("Raw depth and RGB mask shapes differ")
        tf = np.array(transform, copy=True)
        tf[2, 3] += float(policy._observations_cache["robot_height"])
        measurement = measured_point(raw, target_mask, tf, near, far, fx, fy)
        if measurement is not None:
            xyz, support = measurement
            yaw = math.degrees(float(policy._observations_cache["robot_heading"]))
            cue = dict(t=t, xyz=xyz, eye=tf[:3, 3].tolist(), yaw=yaw, score=score, support=support)
            s.history.append(cue)
        emit("surface", t, box=bounds.tolist(), score=score, measured=measurement is not None,
             cue=s.history[-1] if measurement is not None else None, extra_sam=int(extra),
             mask_pixels=int(np.count_nonzero(target_mask)), floor=floor)
        return detections

    native_pointnav = Base._pointnav
    regular_explore_code = ITM._explore.__code__
    regular_act_code = Base.act.__code__

    @wraps(native_pointnav)
    def pointnav(policy, goal, *args, **kwargs):
        action = native_pointnav(policy, goal, *args, **kwargs)
        # Only the ordinary frontier branch makes the explicit stop=False call in
        # _explore. Stair methods can invoke the very same explorer as a subroutine.
        caller = sys._getframe(1)
        ordinary = (caller.f_code is regular_explore_code and caller.f_back.f_code is regular_act_code
                    and kwargs.get("stop") is False)
        del caller
        if not ordinary:
            return action
        t, floor = int(policy._num_steps), int(policy._cur_floor_index)
        s = state(policy)
        raw = int(action.item())
        original = 1 if raw == 0 else raw  # ordinary _explore converts raw STOP to forward
        xy = np.array(policy._observations_cache["robot_xy"], dtype=float)
        yaw = math.degrees(float(policy._observations_cache["robot_heading"]))
        candidate = latest = spatial = None
        trigger = False
        if raw not in (1, 2, 3) or not policy._done_initializing or not policy._climb_stair_over or policy._pitch_angle:
            reason = "native_priority"
            s.remaining = 0
        elif t >= cap - 1 or s.measured_step != t or s.floor != floor:
            reason = "budget_or_frame"
            s.remaining = 0
        elif s.visible_now:
            reason = "current_target_box"
        elif s.remaining:
            x, y, expected_yaw = s.expected
            if s.last_step != t - 1 or math.dist(xy, (x, y)) > .08 or abs(wrap(yaw - expected_yaw)) > 5:
                reason = "motion_or_mode_changed"
                s.remaining = 0
            else:
                reason = "continue_turn"
        elif s.used:
            reason = "opportunity_consumed"
        elif not s.history:
            reason = "no_recent_measured_surface"
        else:
            latest, spatial = choose(s.history, xy, yaw, min(MAX_TURNS, cap - 1 - t))
            selected = spatial if arm == "memory_pilot_spatial" else latest
            if selected:
                trigger = True
                s.used = True
                s.remaining = -int(math.copysign(1, selected)) if arm=="memory_pilot_opposite_one" else selected
                reason = "lost_target_reorient"
            else:
                reason = "no_bearing_change"
        if s.remaining:
            candidate = 2 if s.remaining > 0 else 3
            s.remaining += -1 if s.remaining > 0 else 1
            s.expected = (float(xy[0]), float(xy[1]), wrap(yaw + (TURN if candidate == 2 else -TURN)))
            s.last_step = t
        executed = original if arm == "memory_pilot_shadow" or candidate is None else candidate
        emit("decision", t, floor=floor, native=original, native_pointnav=raw, proposed=candidate,
             executed=executed, triggered=trigger, reason=reason, latest=latest, spatial=spatial,
             xy=xy.tolist(), yaw=yaw, history=[q["t"] for q in s.history])
        if candidate is not None and executed != original:
            policy._pointnav_policy.pointnav_prev_actions.fill_(executed)
            return action.new_full(action.shape, executed)
        return action

    Base._reset = reset
    HabitatMixin._cache_observations = cache
    YOLOv7Client.predict = yolo
    MobileSAMClient.segment_bbox = mask
    Base._update_object_map = observe
    Base._pointnav = pointnav
    return trace
