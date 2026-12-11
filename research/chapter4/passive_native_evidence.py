"""Passively copy evidence at fixed, audited native call sites in a single-episode worker."""
import functools
import hashlib
import importlib
import json
from pathlib import Path
import sys


PINNED = {
    'vlfm.policy.base_objectnav_policy': 'c2e2e89429adff7d9dff88646612b09a66606cde574fae798d9b31e24f3d7a0d',
    'vlfm.mapping.object_point_cloud_map': '28640b5c2193419cba994608d833a1f5e11d120c42642dd45d89edcf92e81066',
    'vlfm.vlm.detections': 'a1e8658aed1315b77afc0a5f5e9a940ee3ee8ae6ffd7468c6af1545da45b281a',
}


def vector(value):
    return None if value is None else value.tolist()


def install(out):
    modules = {}
    for name, digest in PINNED.items():
        mod = importlib.import_module(name)
        if hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest() != digest:
            raise RuntimeError('Unaudited call site: ' + name)
        modules[name] = mod
    base, maps, detections = modules.values()
    policy = base.BaseObjectNavPolicy
    mapping = maps.ObjectPointCloudMap
    det = detections.ObjectDetections
    detector_code = policy._get_object_detections.__code__
    original_act_code = policy.act.__code__
    original_nav_code = policy._pointnav.__code__
    patched = []
    current = None
    out = Path(out)
    stream = (out/'passive_native.jsonl').open('x', encoding='utf-8')
    nsteps = 0
    failures = 0

    def hook(owner, name):
        original = getattr(owner, name)
        def register(make):
            wrapper = functools.wraps(original)(make(original))
            setattr(owner, name, wrapper)
            patched.append((owner, name, original))
            return wrapper
        return register

    def event(group, **data):
        if current is not None:
            current[group].append(data)

    @hook(det, 'filter_by_conf')
    def instrument_filter(original):
        def wrapped(d, threshold):
            caller = sys._getframe(1)
            if current is not None and caller.f_code is detector_code and caller.f_lineno in (600,605):
                local = caller.f_locals
                # The original filter_by_class has already mutated this very instance.
                # The method's own serialization only copies CPU box/logit arrays.
                provider = 'YOLO' if caller.f_lineno == 600 and local['has_coco'] else 'DINO'
                data = d.to_json()
                event('target_filters', provider=provider, policy_line=caller.f_lineno,
                      threshold=float(threshold), target_classes=list(local['target_classes']),
                      native_box_coordinates='normalized_xyxy', **data)
            return original(d, threshold)
        return wrapped

    @hook(mapping, 'update_map')
    def instrument_update(original):
        def wrapped(m, object_name, depth_img, object_mask, tf_camera_to_episodic, min_depth, max_depth, fx, fy):
            pre = len(m.clouds.get(object_name, ()))
            result = original(m, object_name, depth_img, object_mask, tf_camera_to_episodic, min_depth, max_depth, fx, fy)
            cloud = m.clouds.get(object_name, ())
            post = len(cloud)
            if current is not None:
                # Only the newly appended fourth column, already calculated by the native map.
                flags = cloud[pre:post, 3] if post > pre else ()
                in_range = sum(float(flag) == 1.0 for flag in flags)
                event('map_updates', object_name=object_name, before=pre, after=post,
                      sensor_min_m=float(min_depth), sensor_max_m=float(max_depth),
                      appended_native_range_flag_one=in_range, appended_other_range_flag=post-pre-in_range)
            return result
        return wrapped

    @hook(mapping, 'get_best_object')
    def instrument_best(original):
        def wrapped(m, target_class, curr_position):
            caller = sys._getframe(1)
            result = original(m, target_class, curr_position)
            event('best_objects', target=target_class, from_method=caller.f_code.co_name, policy_line=caller.f_lineno,
                  robot_xy_m=vector(curr_position), candidate_xy_m=vector(result))
            return result
        return wrapped

    @hook(policy, '_get_target_object_location')
    def instrument_proposal(original):
        def wrapped(agent, position):
            value = original(agent, position)
            if current is not None:
                current['after_detection_candidate_xy_m'] = vector(value)
                current['robot_xy_m'] = vector(position)
            return value
        return wrapped

    @hook(base, 'rho_theta')
    def instrument_actual(original):
        def wrapped(curr_position, heading, goal):
            caller = sys._getframe(1)
            result = original(curr_position, heading, goal)
            if caller.f_code in (original_act_code, original_nav_code):
                event('goals_used', use='native_object_approach' if caller.f_code is original_act_code else 'pointnav',
                      policy_line=caller.f_lineno, actual_xy_m=vector(goal), robot_xy_m=vector(curr_position),
                      heading_rad=float(heading), rho_m=float(result[0]), theta_rad=float(result[1]))
            return result
        return wrapped

    @hook(policy, 'act')
    def instrument_step(original):
        def wrapped(agent, *args, **kwargs):
            nonlocal current, nsteps, failures
            if current is not None:raise RuntimeError('Concurrent policy use in single-episode diagnostic')
            current = dict(target_filters=[], map_updates=[], best_objects=[], goals_used=[])
            try:
                value = original(agent, *args, **kwargs)
                info = agent._policy_info
                current.update(t=int(agent._num_steps)-1, mode=str(agent.mode), target=str(agent._target_object),
                               map_nonempty=bool(info['target_detected']), map_size=len(agent._object_map.clouds.get(agent._target_object, ())),
                               native_reported_stop_flag=bool(info['stop_called']),
                               last_pointnav_cache_xy_m=vector(info['nav_goal']))
                stream.write(json.dumps(current, allow_nan=False,separators=(',',':'))+'\n')
                stream.flush()
                nsteps += 1
                return value
            except BaseException:
                failures += 1
                raise
            finally:
                current = None
        return wrapped

    def close():
        stream.close()
        for owner, name, original in reversed(patched):
            setattr(owner, name, original)
        with (out/'passive_schema.json').open('x', encoding='utf-8') as f:
            json.dump(dict(schema=1, steps=nsteps, exceptions=failures, source_files=PINNED,
                           code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                           xy_frame='episodic map metric XY', bounds='native sensor clipping; not object depth',
                           target_filters='post class filter, immediately before policy confidence threshold; service-side rejection is unobservable',
                           map_size='native raw class-cloud point count; appended non-one flags pool range and edge cases',
                           goals_used='native rho_theta arguments; empty when the original action computes no local bearing',
                           source_step='zero-based original decision; actual returned action and Qwen in paired trace'),
                      f, indent=2)
    return close
