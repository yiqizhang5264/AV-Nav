"""Bind native first object-cloud writes to a verified contour or its measured surface.

The native policy chooses every box, segment, call, point, and action. Two arms share
the same passive annotations. Only the attested arm changes an empty-map write
without image/surface support, by submitting that contour to the existing verifier.
"""
from contextvars import ContextVar
from dataclasses import dataclass, field
import hashlib
import json
import time

import numpy as np
from scipy.spatial import cKDTree


def project(depth, mask, tf, lo, hi, fx, fy):
    """Deterministic surface sample in the deployed forward/left/up episodic frame."""
    raw = np.asarray(depth)
    mask = np.asarray(mask) > 0
    if raw.shape != mask.shape or fx <= 0 or fy <= 0:
        raise ValueError("Depth and mask must have the same camera and dimensions")
    v, u = np.nonzero(mask & np.isfinite(raw) & (raw > 0) & (raw < 1))
    if len(u) < 24:
        return None
    i = np.linspace(0, len(u)-1, min(len(u), 2048), dtype=int)
    v, u = v[i], u[i]
    z = lo + raw[v, u] * (hi - lo)
    h, w = raw.shape
    local = np.column_stack((z, -(u-w//2)*z/fx, -(v-h//2)*z/fy))
    return local @ tf[:3, :3].T + tf[:3, 3]


def association(a, b):
    if a is None or b is None:
        return False, 0., 0.
    ab = float(np.mean(cKDTree(b).query(a)[0] <= .10))
    ba = float(np.mean(cKDTree(a).query(b)[0] <= .10))
    return min(ab, ba) >= .10 and max(ab, ba) >= .30, ab, ba


def key(image, phrase):
    h = hashlib.sha256(phrase.encode("utf8"))
    h.update(np.asarray(image.shape, dtype="<i8").tobytes())
    h.update(np.ascontiguousarray(image).tobytes())
    return h.hexdigest()


def contour(rgb, mask):
    import cv2
    borders, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    return cv2.drawContours(rgb.copy(), borders, -1, (255, 0, 0), 2)


@dataclass
class State:
    anchor: object = None
    cache: dict = field(default_factory=dict)
    ever_written: bool = False


@dataclass
class Frame:
    policy: object
    rgb: object
    depth: object
    tf: object
    intrinsics: tuple
    state: State
    box_info: dict = field(default_factory=dict)
    selected: object = None
    verified: object = None


def install(out, change_write):
    from vlfm.policy.base_objectnav_policy import BaseObjectNavPolicy, parse_vqa_binary_answer
    from vlfm.vlm.openai_api import OpenAI_API
    from vlfm.vlm.sam import MobileSAMClient
    from vlfm.vlm.detections import ObjectDetections
    from vlfm.mapping.object_point_cloud_map import ObjectPointCloudMap

    if getattr(BaseObjectNavPolicy, "_ch4_attestation_installed", False):
        raise RuntimeError("A process can install one condition")
    BaseObjectNavPolicy._ch4_attestation_installed = True
    current = ContextVar("ch4_write_frame", default=None)
    trace = out / "ch4_attested_write.jsonl"
    trace.touch(exist_ok=False)

    def emit(f, event, **fields):
        with trace.open("a", encoding="utf8") as stream:
            stream.write(json.dumps(dict(event=event, t=int(f.policy._num_steps),
                floor=int(f.policy._cur_floor_index), target=f.policy._target_object, **fields),
                allow_nan=False) + "\n")

    def wrap(cls, method):
        native = getattr(cls, method)
        def decorate(fn):
            def call(*args, **kwargs):
                return fn(native, *args, **kwargs)
            setattr(cls, method, call)
            return call
        return decorate

    @wrap(BaseObjectNavPolicy, "_reset")
    def reset(native, p, *args, **kw):
        result = native(p, *args, **kw)
        p._ch4_attestation = State()
        return result

    @wrap(BaseObjectNavPolicy, "_update_object_map")
    def perceive(native, p, rgb, depth, tf, lo, hi, fx, fy):
        if not hasattr(p, "_ch4_attestation"):
            p._ch4_attestation = State()
        f = Frame(p, rgb, depth, tf, (lo, hi, fx, fy), p._ch4_attestation)
        if p._object_map.has_object(p._target_object):
            f.state.anchor = None
        token = current.set(f)
        try:
            return native(p, rgb, depth, tf, lo, hi, fx, fy)
        finally:
            current.reset(token)

    @wrap(ObjectDetections, "filter_by_conf")
    def filter_conf(native, det, conf_thresh):
        f = current.get()
        if f is not None:
            labels = f.policy._target_object.split("|")
            scores = [float(s) for s, name in zip(det.logits, det.phrases) if name in labels]
            if scores:
                emit(f, "native_threshold", threshold=float(conf_thresh), scores=scores)
        return native(det, conf_thresh)

    @wrap(BaseObjectNavPolicy, "_get_object_detections")
    def detect(native, p, rgb):
        pair = native(p, rgb)
        f = current.get()
        if f:
            h, w = rgb.shape[:2]
            for box, phrase, score in zip(pair[0].boxes, pair[0].phrases, pair[0].logits):
                pixels = np.asarray(box) * np.array([w, h, w, h])
                f.box_info[tuple(pixels.tolist())] = (str(phrase), float(score))
        return pair

    @wrap(MobileSAMClient, "segment_bbox")
    def segment(native, client, rgb, box):
        mask = native(client, rgb, box)
        f = current.get()
        if f is not None:
            f.selected = (mask, f.box_info.get(tuple(box)))
            f.verified = None
        return mask

    def parse(answer):
        try:
            return parse_vqa_binary_answer(answer)
        except (TypeError, ValueError):
            return "invalid"

    def measured(f, mask):
        # Native may replace an all-ones depth with its inferred depth. That
        # synthetic replacement has no directly measured support for transfer.
        return project(f.depth, mask, f.tf, *f.intrinsics)

    def review_anchor(f, mask, image, phrase, verdict):
        digest = key(image, phrase)
        f.state.cache[digest] = verdict
        if verdict == "yes":
            f.verified = mask
            f.state.anchor = (f.policy._target_object, int(f.policy._cur_floor_index),
                              measured(f, mask), int(f.policy._num_steps), digest)
        return digest

    @wrap(OpenAI_API, "detection_refinement")
    def review(native, client, image, phrase):
        reply = native(client, image, phrase)
        f = current.get()
        if f is not None and f.selected and f.selected[1] and f.selected[1][0] == phrase:
            mask, info = f.selected
            if not np.array_equal(contour(f.rgb, mask), image):
                raise RuntimeError("Original review input does not match the selected mask")
            verdict = parse(reply)
            digest = review_anchor(f, mask, image, phrase, verdict)
            emit(f, "native_review", verdict=verdict, score=info[1], image=digest,
                 cloud_before=bool(f.policy._object_map.has_object(f.policy._target_object)))
        return reply

    @wrap(ObjectPointCloudMap, "update_map")
    def write(native, obj, target, depth, mask, tf, lo, hi, fx, fy):
        f = current.get()
        if f is None or f.policy._object_map is not obj or not f.policy._use_vqa:
            return native(obj, target, depth, mask, tf, lo, hi, fx, fy)
        existing = bool(obj.has_object(target))
        cold = not f.state.ever_written
        if existing:
            result = native(obj, target, depth, mask, tf, lo, hi, fx, fy)
            emit(f, "existing_cloud", cloud_after=bool(obj.has_object(target)))
            return result
        if f.selected is None or f.selected[0] is not mask or f.selected[1] is None:
            raise RuntimeError("Cannot bind native write to its selected detector box")
        phrase, score = f.selected[1]
        anchor = f.state.anchor
        start = time.monotonic()
        ab = ba = 0.
        reason = "same_contour" if f.verified is mask else "unbound"
        if reason == "unbound" and anchor and anchor[:2] == (target, int(f.policy._cur_floor_index)):
            linked, ab, ba = association(anchor[2], measured(f, mask))
            if linked:
                reason = "measured_surface"
        verdict = None
        digest = None
        cost = 0
        if reason == "unbound" and change_write:
            annotated = contour(f.rgb, mask)
            digest = key(annotated, phrase)
            if digest in f.state.cache:
                verdict = f.state.cache[digest]
                reason = "exact_cached_review"
            else:
                # Log the extra call separately from originally issued requests.
                token = current.set(None)
                try:
                    verdict = parse(f.policy.openai_client.detection_refinement(annotated, phrase))
                finally:
                    current.reset(token)
                cost = 1
                reason = "current_review"
            review_anchor(f, mask, annotated, phrase, verdict)
        allow = verdict is None or verdict == "yes"
        result = native(obj, target, depth, mask, tf, lo, hi, fx, fy) if allow else None
        after = bool(obj.has_object(target))
        if after:
            f.state.ever_written = True
            f.state.anchor = None
        emit(f, "empty_write", first_ever=cold, initial_flag=bool(f.policy.fist_detect),
             score=score, reason=reason, anchor_step=anchor[3] if anchor else None,
             source_overlap=ab, current_overlap=ba, extra_review=cost, verdict=verdict,
             reviewed_image=digest, allowed=allow, cloud_after=after,
             elapsed_ms=(time.monotonic()-start)*1000)
        return result
