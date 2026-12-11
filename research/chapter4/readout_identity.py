"""Compare both readouts against one actual in-process native SLAM return."""
from copy import copy
from types import SimpleNamespace
import numpy as np


def snapshot(x):
    if x is None:
        return None
    if hasattr(x, "detach"):
        x=x.detach().cpu().numpy()
    return np.asarray(x).copy()


def equal(x,y):
    return x is None and y is None or (x is not None and y is not None and
        x.dtype==y.dtype and x.shape==y.shape and np.array_equal(x,y,equal_nan=True))


def capture(native_readout, p, detections, compact_info):
    if not p._visualize:
        return native_readout(p,detections),dict(visualized=False)
    # Extract all mutable fields used by the compact path before the live native
    # readout. The probe never copies the model, its GPU streams or the SLAM graph.
    ghost=SimpleNamespace(**{k:getattr(p,k) for k in ("_visualize","attributes_embeddings",
        "room_embedding","query_probability","room_coords","room_categories","step_num","task_num","result_path")})
    ghost._traj_vis=copy(p._traj_vis)
    ghost._traj_vis._cached_path_mask=snapshot(p._traj_vis._cached_path_mask)
    ghost.slam=SimpleNamespace(_camera_positions=p.slam._camera_positions,
                               _last_camera_yaw=p.slam._last_camera_yaw)
    output=[]
    original=p.slam.get_uninspected_points
    previous=vars(p.slam).get("get_uninspected_points")
    present="get_uninspected_points" in vars(p.slam)
    def capture_slam(*args,**kw):
        result=original(*args,**kw)
        output.append(result)
        return result
    p.slam.get_uninspected_points=capture_slam
    try:
        info=native_readout(p,detections)
    finally:
        if present:
            p.slam.get_uninspected_points=previous
        else:
            del p.slam.get_uninspected_points
    calls=[]
    def replay(*args,**kw):
        calls.append(1)
        return output[len(calls)-1]
    ghost.slam.get_uninspected_points=replay
    base=SimpleNamespace(_get_policy_info=lambda observer,det:info)
    sink=SimpleNamespace(suppressed=0)
    recorded=compact_info(base,ghost,detections,sink)
    verification=dict(visualized=True,native_calls=len(output),replayed_calls=len(calls),
                     base_return_identity=recorded is info,frame_eq=p.step_num==ghost.step_num,
                     trajectory_n_eq=p._traj_vis._num_drawn_points==ghost._traj_vis._num_drawn_points,
                     path_mask_eq=equal(snapshot(p._traj_vis._cached_path_mask),snapshot(ghost._traj_vis._cached_path_mask)),
                     room_coords_eq=equal(snapshot(p.room_coords),snapshot(ghost.room_coords)),
                     room_classes_eq=equal(snapshot(p.room_categories),snapshot(ghost.room_categories)),
                     collages_would_suppress=sink.suppressed)
    verification["matched"]=len(calls)==len(output) and all(verification[k] for k in ("base_return_identity",
        "frame_eq","trajectory_n_eq","path_mask_eq","room_coords_eq","room_classes_eq"))
    return info,verification
