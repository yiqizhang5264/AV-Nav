"""Opt-in single-environment adapter for the deployed BeliefMapNav v2 policy.

Run install in the policy worker before evaluation. Native perception, VQA, stairs
and STOP retain ownership of their respective decisions. No simulator handles,
episode labels, future images, random draws or extra model requests are used.
"""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from .instance_policy import (Action, Cue, InstanceEvidence, MotionOption,
                              ViewObservation, ViewPrediction, associate_instance, select_option)
from .camera_history import CameraHistory


_FRAME = ContextVar("ch4_current_rgbd", default=None)
_INSTALLED = None
_FWD, _LEFT, _RIGHT = 1, 2, 3
_MAX_AGE = 12
_MAX_EXPERIMENTAL_ACTIONS = 16
FORK_ARMS = ("one_frontier", "one_direct", "one_review")


def _wrap(degrees):
    return (degrees + 180) % 360 - 180


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float

    def move(self, action, step_m, turn_deg):
        if action == _FWD:
            theta = math.radians(self.yaw)
            return Pose(self.x + step_m * math.cos(theta), self.y + step_m * math.sin(theta), self.yaw)
        return Pose(self.x, self.y, _wrap(self.yaw + (turn_deg if action == _LEFT else -turn_deg)))


def _pose(policy):
    obs = policy._observations_cache
    return Pose(*map(float, obs["robot_xy"][:2]), math.degrees(float(obs["robot_heading"])))


def _clear_segment(obstacle, src, dst):
    """Read the actual deployed map's [pixel_y,pixel_x] convention."""
    n = max(2, 1 + math.ceil(math.dist((src.x, src.y), (dst.x, dst.y)) * obstacle.pixels_per_meter * 2))
    path = np.linspace([src.x, src.y], [dst.x, dst.y], n)
    x, y = obstacle._xy_to_px(path).T
    free = obstacle._navigable_map
    if np.any((x < 0) | (y < 0) | (x >= free.shape[1]) | (y >= free.shape[0])):
        return False
    return bool(np.all(free[y, x]) and np.all(obstacle.explored_area[y, x]))


def _box_point(box, depth, transform, lo, hi, fx, fy):
    """Unsegmented RGB-D estimate, deliberately ineligible for goal handoff."""
    h, w = depth.shape
    x1, y1, x2, y2 = np.clip(box, 0, 1) * [w, h, w, h]
    if x2 - x1 < 3 or y2 - y1 < 3:
        return None
    # Centre patch only; reject multiple depths and saturation instead of
    # inventing a spatial point when the target edge is all that is visible.
    u = np.clip(np.rint(np.linspace(x1*.7+x2*.3, x1*.3+x2*.7, 7)).astype(int), 0, w-1)
    v = np.clip(np.rint(np.linspace(y1*.7+y2*.3, y1*.3+y2*.7, 7)).astype(int), 0, h-1)
    ux, vy = np.meshgrid(u, v)
    d = depth[vy, ux]
    keep = np.isfinite(d) & (d > 0) & (d < .99)
    if keep.sum() < 25:
        return None
    metric = lo + (hi-lo)*d[keep]
    if np.quantile(metric, .8)-np.quantile(metric, .2) > max(.25, .15*np.median(metric)):
        return None
    local = np.stack([metric, -(ux[keep]-w//2)*metric/fx, -(vy[keep]-h//2)*metric/fy], axis=1)
    return tuple(map(float, np.median(local, axis=0) @ transform[:3, :3].T + transform[:3, 3]))


def _goal_from_native_cloud(cloud, camera, closest):
    """Gate proof and deterministic subsample stability on the cloud already produced."""
    arr = np.asarray(cloud)
    if arr.ndim != 2 or arr.shape[1] < 3 or len(arr) < 20:
        return None
    xyz = arr[:, :3]
    if not np.isfinite(xyz).all() or np.linalg.norm(np.asarray(closest[:3])-camera) >= 1.0:
        return None
    # The deployed default uses the nearest XY point for navigation. Estimate
    # its variability over disjoint deterministic subsets, without advancing RNG.
    nav_points = []
    for offset in range(5):
        subset = xyz[offset::5]
        nav_points.append(subset[np.argmin(np.linalg.norm(subset[:, :2]-camera[:2], axis=1))])
    center = np.median(nav_points, axis=0)
    spread = float(np.max(np.linalg.norm(np.asarray(nav_points)[:, :2]-center[:2], axis=1)))
    if spread > .20:
        return None
    return tuple(map(float, center)), spread


def _box_key(box):
    return tuple(round(float(x), 5) for x in box)


def _intersection(a, b):
    dx = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    dy = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda p: max(0., p[2]-p[0])*max(0., p[3]-p[1])
    return dx*dy / max(1e-12, area(a)+area(b)-dx*dy)


@dataclass
class RayFrame:
    """A small real depth snapshot in the deployed camera basis (forward, left, up)."""
    transform: object
    depths: object
    shape: tuple
    fx: float
    fy: float
    stride: int

    @classmethod
    def from_capture(cls, c):
        stride = max(1, min(c.depth.shape)//60)
        d = c.depth[::stride, ::stride].astype(np.float32)
        valid = np.isfinite(d) & (d > 0) & (d < .99)
        d = np.where(valid, c.near+(c.far-c.near)*d, np.nan)
        return cls(c.transform.copy(), d, c.depth.shape, c.fx, c.fy, stride)

    def relations(self, points):
        cam = (points-self.transform[:3,3]) @ self.transform[:3,:3]
        z = cam[:,0]
        x = np.rint((self.shape[1]//2 - self.fx*cam[:,1]/np.maximum(z,.001))/self.stride).astype(int)
        y = np.rint((self.shape[0]//2 - self.fy*cam[:,2]/np.maximum(z,.001))/self.stride).astype(int)
        h,w = self.depths.shape
        inside = (z>.01)&(x>0)&(y>0)&(x<w-1)&(y<h-1)
        x,y = x.clip(1,w-2), y.clip(1,h-2)
        neighbours = np.stack([self.depths[y,x],self.depths[y+1,x],self.depths[y-1,x],
                               self.depths[y,x+1],self.depths[y,x-1]])
        # Avoid declaring rays near a depth discontinuity free/occluded.
        lower, upper = np.min(neighbours,axis=0), np.max(neighbours,axis=0)
        certain = inside & ((upper-lower)<.20)
        return certain & (z+.08<lower), certain & (z-.08>upper)


def _surface_proxy(b, point, c):
    """Bounded constant-depth patch, extending cropped edges by half a box width."""
    if point is None:
        return None
    h,w = c.depth.shape
    z = float(((np.asarray(point)-c.transform[:3,3]) @ c.transform[:3,:3])[0])
    if z <= 0:
        return None
    x1,y1,x2,y2 = b
    span_x,span_y=x2-x1,y2-y1
    if x1 <= .03: x1 -= .5*span_x
    if x2 >= .97: x2 += .5*span_x
    if y1 <= .03: y1 -= .5*span_y
    if y2 >= .97: y2 += .5*span_y
    u,v = np.meshgrid(np.linspace(x1*w,x2*w,11), np.linspace(y1*h,y2*h,7))
    local = np.stack([np.full(u.size,z), -(u.ravel()-w//2)*z/c.fx, -(v.ravel()-h//2)*z/c.fy],axis=1)
    return local @ c.transform[:3,:3].T + c.transform[:3,3]


@dataclass
class Capture:
    policy: object
    stream: object
    depth: object
    transform: object
    near: float
    far: float
    fx: float
    fy: float
    boxes: dict = field(default_factory=dict)
    box_sources: dict = field(default_factory=dict)
    responses: dict = field(default_factory=dict)
    reviews: dict = field(default_factory=dict)
    points: dict = field(default_factory=dict)
    last_box: object = None
    last_mask: object = None
    cloud_box: object = None
    reviewed_mask: object = None


@dataclass
class Seen:
    evidence: InstanceEvidence
    last_t: int
    box: tuple
    ray: float
    ref_range: float | None
    handoff: object = None
    handoff_t: int = -1000
    used_group_counts: set = field(default_factory=set)
    snapshots: dict = field(default_factory=dict)
    surface: object = None


@dataclass
class Plan:
    target: str
    floor: str
    actions: tuple
    last_step: int
    expected: Pose


class State:
    def __init__(self, use_camera_history=False):
        self.tracks = {}
        self.plan = None
        self.spent = 0
        self.fork_consumed = False
        self.camera_history = CameraHistory() if use_camera_history else None
        self.last_camera_height = None


def _commit(c):
    p = c.policy
    s = p._ch4_state
    t = int(p._num_steps)
    floor = str(p._cur_floor_index)
    category = p._target_object
    pose = _pose(p)
    if s.camera_history is not None:
        s.last_camera_height = None
        if c.responses and not p._pitch_angle and p._climb_stair_over:
            s.last_camera_height = float(c.transform[2,3])
            h,w = c.depth.shape
            s.camera_history.record(floor,pose.x,pose.y,pose.yaw,s.last_camera_height,
                                    c.fx,c.fy,c.near,w,h)
    rows = []
    # Fallback services may return the same box. Prefer actual reviewed masks
    # and then a stronger return. Never add two positive votes at one timestep.
    ranked = sorted(c.boxes, key=lambda b: (b in c.reviews, c.boxes[b]), reverse=True)
    chosen = []
    for b in ranked:
        if any(_intersection(b, prior) > .70 for prior in chosen):
            continue
        chosen.append(b)
        quality = float(c.boxes[b])
        verdict = c.reviews.get(b)
        cue = verdict if verdict in (Cue.ACCEPT, Cue.REJECT) else Cue.WEAK
        verified = c.points.get(b) if cue == Cue.ACCEPT else None
        point = verified[0] if verified else _box_point(b, c.depth, c.transform, c.near, c.far, c.fx, c.fy)
        ray = _wrap(pose.yaw - math.degrees(math.atan(((b[0]+b[2])/2-.5)*c.depth.shape[1]/c.fx)))
        tracks = [row.evidence for row in s.tracks.values() if t-row.last_t <= _MAX_AGE]
        association = associate_instance(tracks, category, floor, point, .65, .15)
        if association.status == "ambiguous":
            rows.append(dict(box=b, cue=cue.value, association="ambiguous", score=quality))
            continue
        key = association.instance_id
        if key and s.tracks[key].last_t == t:
            rows.append(dict(box=b, cue=cue.value, association="same_frame_collision", score=quality))
            continue
        if key is None:
            key = str(len(s.tracks)+1)
            s.tracks[key] = Seen(InstanceEvidence(key, category, floor), t, b, ray, None)
        row = s.tracks[key]
        bearing, distance = None, None
        if point is not None:
            distance = math.dist(point, c.transform[:3, 3])
            bearing = math.degrees(math.atan2(pose.y-point[1], pose.x-point[0]))
        geometric_quality = max(.05, min(1., 1-abs((b[0]+b[2])-1)))
        row.evidence.add(ViewObservation(t, cue, pose.yaw, geometric_quality, point, bearing,
                                         distance if distance and distance > 0 else None))
        row.last_t, row.ray, row.box = t, ray, b
        row.ref_range = math.hypot(point[0]-pose.x, point[1]-pose.y) if point is not None else None
        # Store the representative snapshots only; one image at the same
        # direction cannot supply independent evidence by repeated frame count.
        if cue != Cue.REJECT and point is not None:
            reps = row.evidence.representatives()[-4:]
            frames = {v.frame for v in reps}
            row.snapshots = {k:v for k,v in row.snapshots.items() if k in frames}
            if t in frames:
                row.snapshots[t] = RayFrame.from_capture(c)
            row.surface = _surface_proxy(b,point,c)
        if verified:
            row.handoff, row.handoff_t = verified[0], t
        if cue == Cue.REJECT:
            row.handoff = None
        rows.append(dict(box=b, cue=cue.value, original_review=verdict.value if verdict else "not_run",
                         detector_returns=c.box_sources.get(b,[]),
                         instance=key, score=quality, anchor=point,
                         stable_rejected_cloud=bool(verified), native_point_spread=verified[1] if verified else None))
    c.stream("observations", p, candidates=rows)


def _project(row, pose, hfov):
    """Measured box extent projected onto a level camera; no shape completion."""
    b = row.box
    anchor = row.evidence.anchor()
    ray, ratio = row.ray, 1.
    if anchor is not None and row.ref_range:
        dx, dy = anchor[0]-pose.x, anchor[1]-pose.y
        ray = math.degrees(math.atan2(dy, dx))
        # The deployed map's third axis is height above the local floor. Use
        # only horizontal range changes here, avoiding any simulator pose query.
        old_pose_range = row.ref_range
        ratio = min(2., old_pose_range / max(.20, math.hypot(dx, dy)))
    offset = _wrap(ray-pose.yaw)
    width = max(.001, (b[2]-b[0])*hfov*ratio)
    visible_width = max(0., min(hfov/2,offset+width/2) - max(-hfov/2,offset-width/2))
    visible = min(1., visible_width/width)
    area = min(1., max(0., (b[2]-b[0])*(b[3]-b[1])) * ratio**2 * visible)
    if row.surface is not None and row.snapshots:
        points = row.surface
        invalid = np.zeros(len(points), dtype=bool)
        for snap in row.snapshots.values():
            in_free, behind = snap.relations(points)
            invalid |= in_free
            if math.hypot(pose.x-snap.transform[0,3],pose.y-snap.transform[1,3]) < .04:
                invalid |= behind
        deltas = points[:,:2] - [pose.x,pose.y]
        angles = np.degrees(np.arctan2(deltas[:,1],deltas[:,0]))
        in_frame = np.abs((angles-pose.yaw+180)%360-180) <= hfov/2
        area *= float(np.sum(in_frame & ~invalid) / max(1, np.sum(in_frame)))
    # Foresee better framing even when the optical centre stays the same.
    current_framing = max(0., 1-abs(offset)/(hfov/2))
    history_framing = max(0., 1-abs((b[0]+b[2])-1))
    framing_gain = max(0., current_framing-history_framing)
    reps = row.evidence.representatives()
    gap = min((abs(_wrap(pose.yaw-v.camera_heading)) for v in reps), default=0.)
    yaw_novelty = min(1., gap/max(hfov, 1.))
    novelty = min(1., framing_gain + yaw_novelty + min(.5, abs(math.log(max(ratio, .01)))))
    return ViewPrediction(area, novelty)


def _motion_candidates(p, row, pose, step_m, turn_deg):
    """Return only physically executable rotations and known free short translations."""
    options = [MotionOption("frontier", Action.EXPLORE, 1, True)]
    sequences = {}
    hfov = math.degrees(float(p._camera_fov))
    variants = [("turn_left", Action.REVIEW, (_LEFT,)), ("turn_right", Action.REVIEW, (_RIGHT,))]
    if row.evidence.anchor() is not None:
        # Translation with no change of lateral bearing cannot pass as a
        # lateral disocclusion; add a short diagonal followed by re-alignment.
        for key, seq in (("diag_left", (_LEFT,_FWD,_RIGHT)),
                         ("diag_right", (_RIGHT,_FWD,_LEFT))):
            variants.append((key, Action.REVIEW, seq))
        anchor = row.evidence.anchor()
        target_ray = math.degrees(math.atan2(anchor[1]-pose.y, anchor[0]-pose.x))
        signed = _wrap(target_ray-pose.yaw)
        turns = int(abs(signed)/turn_deg+.5)
        seq = ((_LEFT if signed >= 0 else _RIGHT),)*turns + (_FWD,)
        variants.append(("approach", Action.APPROACH, seq))
    for key, kind, seq in variants:
        at = pose
        intermediate = []
        for action in seq:
            following = at.move(action, step_m, turn_deg)
            if action == _FWD and not _clear_segment(p._obstacle_map, at, following):
                break
            at = following
            view = _project(row, at, hfov)
            state = p._ch4_state
            if (state.camera_history is not None and state.camera_history.contains(
                    str(p._cur_floor_index),at.x,at.y,at.yaw,state.last_camera_height)):
                view=ViewPrediction(view.area,0.)
            intermediate.append(view)
        else:
            best_path = max(intermediate[:-1], key=lambda p: p.gain(), default=None)
            options.append(MotionOption(key, kind, len(seq), True, end=intermediate[-1],
                                        en_route=best_path, reserve_steps=1, turn_in_place=_FWD not in seq))
            sequences[key] = seq
    return options, sequences


def _pick(p, arm, budget, step_m, turn_deg):
    s, t = p._ch4_state, int(p._num_steps)
    pose = _pose(p)
    rows = [r for r in s.tracks.values() if r.evidence.floor == str(p._cur_floor_index)
            and t-r.last_t <= _MAX_AGE and r.evidence.status() not in ("unknown","rejected")]
    best = None
    for row in rows:
        groups = len(row.evidence.representatives())
        if groups in row.used_group_counts or (row.evidence.anchor() is None and row.last_t != t):
            continue
        options, sequences = _motion_candidates(p, row, pose, step_m, turn_deg)
        options = [o for o in options if o.steps <= _MAX_EXPERIMENTAL_ACTIONS-s.spent]
        if arm == "fixed":
            key = "turn_left" if _wrap(row.ray-pose.yaw) >= 0 else "turn_right"
            options = [o for o in options if o.key in (key, "frontier")]
            if budget-t < 2 or not any(o.key == key for o in options):
                continue
            choice = next(o for o in options if o.key == key)
            reason = "fixed_one_turn_toward_ray"
        elif arm in ("evidence","direct"):
            # No dedicated review. Corroborated weak instances may take a
            # reversible direct step; global STOP still requires native gates.
            if arm=="evidence" and groups < 2:
                continue
            options = [o for o in options if o.action != Action.REVIEW]
            choice = next((o for o in options if o.action == Action.APPROACH and
                           o.steps+o.reserve_steps <= budget-t), None)
            if choice is None:
                continue
            reason = "multi_view_direct_probe" if arm=="evidence" else "shared_trigger_direct_probe"
        else:
            decision = select_option(row.evidence, options, max(0,budget-t), localization_ok=False)
            choice, reason = decision.option, decision.reason
        if choice is None or choice.action == Action.EXPLORE:
            continue
        rank = (choice.score(), -choice.steps, row.last_t)
        if best is None or rank > best[0]:
            comparisons = [{"key":o.key, "action":o.action.value, "steps":o.steps,
                            "score":o.score()} for o in options]
            best = (rank, row, groups, choice, sequences[choice.key], reason, comparisons)
    return best


def _first_fork(p, budget, step_m, turn_deg):
    """Find a common decision at which both approach and a dedicated review are feasible."""
    state = p._ch4_state
    t = int(p._num_steps)
    eligible = [r for r in state.tracks.values() if r.last_t == t and
                r.evidence.floor == str(p._cur_floor_index) and r.evidence.anchor() is not None and
                r.evidence.status() in ("weak", "conflicting")]
    for row in sorted(eligible, key=lambda r: int(r.evidence.instance_id)):
        options, sequences = _motion_candidates(p, row, _pose(p), step_m, turn_deg)
        affordable = [o for o in options if o.steps+o.reserve_steps <= budget-t and
                      o.steps <= _MAX_EXPERIMENTAL_ACTIONS]
        approach = next((o for o in affordable if o.action == Action.APPROACH), None)
        decision = select_option(row.evidence, affordable, budget-t)
        if approach and decision.option and decision.option.action == Action.REVIEW:
            return row, approach, decision.option, sequences
    return None


def install(arm, out, step_budget=500, *, step_m=.25, turn_deg=30., on_capture=None):
    """Install once in an isolated evaluator worker. Return the JSONL log path.

    Arms: baseline (passive trace), shared (accepted gated points only),
    evidence (adds corroborated reversible approach), fixed (one fixed turn),
    active (compares prospective approach and view options).
    """
    global _INSTALLED
    if arm not in {"baseline","shared","evidence","direct","fixed","active","history_active",*FORK_ARMS} or step_budget < 1:
        raise ValueError("invalid arm or budget")
    if not (0 < step_m < math.inf and 0 < turn_deg <= 180):
        raise ValueError("invalid primitive dimensions")
    if _INSTALLED is not None:
        raise RuntimeError("use one isolated process per arm")
    from vlfm.policy.base_objectnav_policy import BaseObjectNavPolicy, TorchActionIDs_plook, parse_vqa_binary_answer
    from vlfm.policy.itm_policy import BaseITMPolicy
    from vlfm.vlm.detections import ObjectDetections
    from vlfm.vlm.grounding_dino import GroundingDINOClient
    from vlfm.vlm.yolov7 import YOLOv7Client
    from vlfm.vlm.openai_api import OpenAI_API
    from vlfm.vlm.sam import MobileSAMClient
    from vlfm.mapping.object_point_cloud_map import ObjectPointCloudMap

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"ch4_{arm}_{os.getpid()}_{time.time_ns()}.jsonl"
    with path.open("x", encoding="utf-8") as f:
        f.write(json.dumps(dict(event="install", arm=arm, step_budget=step_budget,
                step_m=step_m, turn_deg=turn_deg, freshness_steps=_MAX_AGE,
                max_aux_actions=_MAX_EXPERIMENTAL_ACTIONS,
                scope="training-free RGB-D pilot; bounded planar proxy checked against observed free rays, no GP completion, calibrated value table or learned outcome model"))+"\n")

    def emit(event, policy, **fields):
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(dict(event=event, episode_counter=int(policy.counter),
                    t=int(policy._num_steps), floor=int(policy._cur_floor_index), **fields),
                    allow_nan=False)+"\n")

    def hook(cls, name):
        def decorator(wrapper):
            original = getattr(cls, name)
            @wraps(original)
            def replacement(self, *args, **kwargs):
                return wrapper(original, self, *args, **kwargs)
            setattr(cls, name, replacement)
            return replacement
        return decorator

    @hook(BaseObjectNavPolicy, "_reset")
    def reset(original, p, *a, **kw):
        result = original(p,*a,**kw)
        p._ch4_state = State(arm=="history_active")
        emit("reset", p)
        return result

    @hook(BaseObjectNavPolicy, "_update_object_map")
    def perception(original, p, rgb, depth, tf, lo, hi, fx, fy):
        if not hasattr(p, "_ch4_state"):
            p._ch4_state = State(arm=="history_active")
        c = Capture(p,emit,depth,tf,lo,hi,fx,fy)
        token = _FRAME.set(c)
        try:
            result = original(p,rgb,depth,tf,lo,hi,fx,fy)
            _commit(c)
            if on_capture is not None:
                on_capture(c,rgb)
            return result
        finally:
            _FRAME.reset(token)

    @hook(ObjectDetections, "filter_by_conf")
    def threshold(original, d, *a, **kw):
        c = _FRAME.get()
        if c is not None:
            labels = c.policy._target_object.split("|")
            for box, score, label in zip(d.boxes,d.logits,d.phrases):
                if label in labels:
                    b = _box_key(box.tolist())
                    if len(b) == 4 and all(map(math.isfinite,b)) and b[0] < b[2] and b[1] < b[3]:
                        val = float(score)
                        if math.isfinite(val):
                            c.boxes[b] = max(val, c.boxes.get(b,0.))
                            threshold_value = a[0] if a else kw["conf_thresh"]
                            c.box_sources.setdefault(b,[]).append(dict(
                                model=c.responses.get(id(d),"unknown"),score=val,
                                client_threshold=float(threshold_value)))
                            if on_capture is not None:
                                c.box_sources[b][-1]["raw_xyxy_normalized"]=box.tolist()
        return original(d,*a,**kw)

    def capture_detector(cls, label):
        @hook(cls, "predict")
        def predict(original,client,*a,**kw):
            result = original(client,*a,**kw)
            c = _FRAME.get()
            if c is not None:
                c.responses[id(result)] = label
            return result
    capture_detector(YOLOv7Client,"YOLOv7")
    capture_detector(GroundingDINOClient,"GroundingDINO")

    @hook(MobileSAMClient, "segment_bbox")
    def sam(original, client, image, bbox):
        mask = original(client,image,bbox)
        c = _FRAME.get()
        if c is not None:
            h,w = image.shape[:2]
            c.last_box = _box_key(np.asarray(bbox)/np.array([w,h,w,h]))
            c.last_mask = mask
            c.reviewed_mask = None
        return mask

    @hook(OpenAI_API, "detection_refinement")
    def vqa(original, client, image, object):
        answer = original(client,image,object)
        c = _FRAME.get()
        if c is not None and c.last_box in c.boxes:
            try:
                verdict = parse_vqa_binary_answer(answer)
            except (ValueError, TypeError):
                verdict = None
            c.reviews[c.last_box] = {"yes":Cue.ACCEPT,"no":Cue.REJECT}.get(verdict, Cue.UNKNOWN)
            if verdict == "yes":
                c.reviewed_mask = c.last_mask
        return answer

    @hook(ObjectPointCloudMap, "update_map")
    def cloud_update(original, obj, name, depth, mask, *a, **kw):
        c = _FRAME.get()
        if c is None:
            return original(obj,name,depth,mask,*a,**kw)
        # Exact mask identity links refinement to this update. No review on
        # this mask means no handoff, even if the deployed first-detection flag
        # was already lowered by an unrelated candidate.
        c.cloud_box = (c.last_box if mask is c.last_mask and mask is c.reviewed_mask and c.reviews.get(c.last_box) == Cue.ACCEPT
                       and obj.use_dbscan and "toilet" not in name.lower() else None)
        if c.cloud_box is not None:
            measured = c.depth[np.asarray(mask)>0]
            if (not len(measured) or
                    np.mean(np.isfinite(measured) & (measured>0) & (measured<.99)) < .6):
                c.cloud_box = None
        try:
            return original(obj,name,depth,mask,*a,**kw)
        finally:
            c.cloud_box = None

    @hook(ObjectPointCloudMap, "_get_closest_point")
    def closest(original, obj, cloud, position):
        value = original(obj,cloud,position)
        c = _FRAME.get()
        if c is not None and c.cloud_box is not None and len(position) == 3:
            verified = _goal_from_native_cloud(cloud, position, value)
            if verified:
                c.points[c.cloud_box] = verified
        return value

    @hook(BaseObjectNavPolicy, "_get_target_object_location")
    def goal(original, p, position):
        native = original(p, position)
        state = p._ch4_state
        if native is not None:
            if state.plan:
                emit("option_end", p, reason="native_target_takeover", instance=state.plan.target)
                state.plan = None
            return native
        if arm == "baseline" or arm in FORK_ARMS:
            return None
        if not p._climb_stair_over or not p._done_initializing or p._pitch_angle:
            return None
        blocked = np.asarray(p.invalied_navigation_goal).reshape(-1,2)
        candidates = []
        for row in p._ch4_state.tracks.values():
            if (row.evidence.floor != str(p._cur_floor_index) or row.handoff is None
                    or p._num_steps-row.handoff_t > _MAX_AGE or row.evidence.status() != "accepted"):
                continue
            xy = np.asarray(row.handoff[:2], dtype=float)
            if len(blocked) and np.any(np.linalg.norm(blocked-xy,axis=1) < 2.):
                continue
            candidates.append((np.linalg.norm(xy-position),row.evidence.instance_id,xy))
        if candidates:
            _, iid, xy = min(candidates,key=lambda item:(item[0],item[1]))
            if state.plan:
                emit("option_end",p,reason="verified_target_takeover",instance=state.plan.target)
                state.plan = None
            emit("shared_handoff",p,instance=iid,goal_xy=xy.tolist())
            return xy
        return None

    @hook(BaseITMPolicy, "_explore")
    def explore(original, p, obs):
        if arm in ("baseline","shared") or p._pitch_angle or not p._climb_stair_over:
            return original(p,obs)
        state = p._ch4_state
        t, floor = int(p._num_steps), str(p._cur_floor_index)
        pose = _pose(p)
        pending = state.plan
        if pending:
            reason = None
            if (pending.last_step != t-1 or pending.floor != floor or
                    state.tracks[pending.target].evidence.status() in ("unknown","rejected")):
                reason = "interrupted"
            elif (math.dist((pose.x,pose.y),(pending.expected.x,pending.expected.y)) > .08
                  or abs(_wrap(pose.yaw-pending.expected.yaw)) > 5):
                reason = "pose_mismatch"
            elif not pending.actions:
                reason = "arrived"
            if reason:
                emit("option_end",p,reason=reason,instance=pending.target,
                     reached_pose=[pose.x,pose.y,pose.yaw])
                state.plan = None
        if state.plan is None and arm in FORK_ARMS:
            if state.fork_consumed:
                return original(p,obs)
            fork = _first_fork(p,step_budget,step_m,turn_deg)
            if fork is None:
                return original(p,obs)
            row,approach,review,sequences = fork
            state.fork_consumed = True
            iid = row.evidence.instance_id
            emit("common_opportunity",p,instance=iid,approach=approach.key,review=review.key,
                 approach_sequence=sequences[approach.key],review_sequence=sequences[review.key])
            if arm == "one_frontier":
                return original(p,obs)
            selected = approach if arm == "one_direct" else review
            seq = sequences[selected.key]
            state.plan = Plan(iid,floor,seq,t,pose)
            emit("option",p,key=selected.key,action=selected.action.value,reason=arm,
                 instance=iid,primitives=list(seq),source_groups=len(row.evidence.representatives()))
        elif state.plan is None and state.spent < _MAX_EXPERIMENTAL_ACTIONS:
            selected = _pick(p, arm, step_budget, step_m, turn_deg)
            if selected:
                _, row, groups, selected_option, seq, reason, comparisons = selected
                row.used_group_counts.add(groups)
                state.plan = Plan(row.evidence.instance_id,floor,seq,t,pose)
                emit("option",p,key=selected_option.key,action=selected_option.action.value,
                     reason=reason,instance=row.evidence.instance_id,primitives=list(seq),
                     source_groups=groups,heuristic=selected_option.score(),comparisons=comparisons)
        plan = state.plan
        if plan is None or t >= step_budget:
            return original(p,obs)
        action = plan.actions[0]
        expected = pose.move(action,step_m,turn_deg)
        if action == _FWD and not _clear_segment(p._obstacle_map,pose,expected):
            emit("option_end",p,reason="new_obstacle",instance=plan.target)
            state.plan = None
            return original(p,obs)
        state.plan = Plan(plan.target,floor,plan.actions[1:],t,expected)
        state.spent += 1
        actions = {_FWD:TorchActionIDs_plook.MOVE_FORWARD, _LEFT:TorchActionIDs_plook.TURN_LEFT,
                   _RIGHT:TorchActionIDs_plook.TURN_RIGHT}
        emit("primitive",p,action=action,instance=plan.target)
        return actions[action].to(p.device)

    _INSTALLED = path
    return path
