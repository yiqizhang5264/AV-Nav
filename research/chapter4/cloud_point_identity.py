"""Bind an RGB-D target point to a visible HM3D semantic surface, offline only."""

import math

import numpy as np


def norm(name):
    return " ".join(name.lower().replace("_", " ").split())


def probe(goal, ref_depth, mesh_depth, labels, *, legal, source_instance,
          names, aliases, pose_calibrated, scene_calibrated, tolerance=.05):
    """Return observable surface and 3-D point identity separately in metric camera coordinates."""
    result = {"point_identity": "unknown", "reason": None, "surface_identity": None}
    if goal is None:
        return dict(result, reason="no_point")
    uv = goal.get("camera_uv")
    z = goal.get("camera_z_m")
    if uv is None or len(uv) != 2 or not all(math.isfinite(float(x)) for x in uv):
        return dict(result, reason="invalid_projection")
    if z is not None and (not math.isfinite(float(z)) or z <= 0):
        return dict(result, reason="behind_camera_or_invalid_depth")
    u, v = map(float, uv)
    h, w = labels.shape
    # Integer coordinates index the source pinhole; never clamp rays to an image edge.
    if not (0 <= u <= w - 1 and 0 <= v <= h - 1):
        return dict(result, reason="out_of_view", camera_uv=[u, v])
    xi, yi = int(math.floor(u + .5)), int(math.floor(v + .5))
    sensor, reconstructed = float(ref_depth[yi, xi]), float(mesh_depth[yi, xi])
    instance = int(labels[yi, xi])
    name = names.get(instance)
    nearby = labels[max(yi-1,0):yi+2, max(xi-1,0):xi+2]
    central_pixels = int((nearby == instance).sum())
    if instance < 0 or not name:
        surface = "unknown"
    elif instance == source_instance:
        surface = "same_legal"
    elif instance in legal:
        surface = "other_legal" if source_instance is not None else "legal_source_unresolved"
    elif norm(name) in aliases:
        surface = "same_named_nonlegal"
    else:
        surface = "other_named_surface"
    result.update(camera_uv=[u, v], nearest_pixel=[xi, yi], camera_z_m=z,
                  sensor_z_m=sensor if math.isfinite(sensor) else None,
                  mesh_z_m=reconstructed if math.isfinite(reconstructed) else None,
                  surface_id=instance, surface_name=name, surface_identity=surface,
                  homogeneous_pixels=central_pixels, neighborhood_pixels=int(nearby.size))
    if not all(math.isfinite(x) and x > 0 for x in (sensor, reconstructed)):
        return dict(result, reason="no_comparable_surface_depth")
    result["sensor_minus_mesh_m"] = sensor - reconstructed
    if z is None:
        return dict(result, reason="missing_point_depth")
    result["point_minus_sensor_m"] = z - sensor
    result["point_minus_mesh_m"] = z - reconstructed
    result["tolerance_support"] = {
        str(t): max(abs(z-sensor), abs(z-reconstructed), abs(sensor-reconstructed)) <= t
        for t in (.02, .05, .10)
    }
    if not pose_calibrated:
        return dict(result, reason="full_frame_crosscheck_failed")
    if abs(sensor-reconstructed) > tolerance:
        return dict(result, reason="mesh_sensor_depth_disagreement")
    if z - sensor > tolerance:
        return dict(result, reason="point_behind_visible_surface")
    if sensor - z > tolerance:
        return dict(result, reason="point_in_front_of_visible_surface")
    if abs(z-reconstructed) > tolerance:
        return dict(result, reason="point_mesh_depth_disagreement")
    if central_pixels != nearby.size:
        return dict(result, reason="semantic_boundary")
    if surface == "unknown":
        return dict(result, reason="unassigned_semantic_mesh")
    if scene_calibrated is not True:
        return dict(result, reason="missing_independent_scene_confirmation")
    return dict(result, point_identity=surface, reason="passed")


def positions(record):
    """Enumerate every requested seed and gate, including missing goals."""
    for trial in record["trials"]:
        for branch in ("native", "without_near_gate"):
            yield trial["seed"], branch, (trial.get(branch) or {}).get("goal")
