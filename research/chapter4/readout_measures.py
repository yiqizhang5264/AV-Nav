"""Measure room-coordinate/category joint order, full frontier gains, and same-frame native/compact identity."""
import base64
import hashlib
import numpy as np


def array(x):
    if hasattr(x,'detach'):x=x.detach().cpu().numpy()
    return np.ascontiguousarray(x)


def raw(x):
    a=array(x)
    return dict(dtype=a.dtype.str,shape=list(a.shape),bytes=base64.b64encode(a.tobytes()).decode('ascii'),values=a.tolist())


def room_pairs(coords,classes):
    if coords is None or classes is None:return dict(coords_none=coords is None,classes_none=classes is None)
    x=array(coords);c=array(classes)
    if len(x)!=len(c):raise ValueError('One native room class is required per coordinate')
    if len(x):
        columns=[*x.reshape(len(x),-1).T,*c.reshape(len(c),-1).T]
        order=np.lexsort(tuple(reversed(columns)))
        xs,cs=x[order],c[order]
    else:xs,cs=x,c
    return dict(n=len(x),coord_shape=list(x.shape),class_shape=list(c.shape),coord_dtype=x.dtype.str,class_dtype=c.dtype.str,
        raw_coord=hashlib.sha256(x.tobytes()).hexdigest(),raw_class=hashlib.sha256(c.tobytes()).hexdigest(),
        sorted_coord=hashlib.sha256(xs.tobytes()).hexdigest(),sorted_class=hashlib.sha256(cs.tobytes()).hexdigest())


def measure(policy):
    return dict(room=room_pairs(policy.room_coords,policy.room_categories),
                gains=[dict(xy=raw(k),four_axis_gains=[raw(g) for g in v[:4]]) for k,v in policy.gain_dict.items()])