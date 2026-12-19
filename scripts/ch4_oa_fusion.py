"""Circular fusion. Inputs are only observations associated with the current track."""
import math
import numpy as np


def unit(yaw):
    a = math.radians(yaw)
    return np.array([math.cos(a), math.sin(a)])


def orient(g, yaw):
    """Rotate the full frame about its estimated centre, keeping dimensions unchanged."""
    n = unit(yaw)
    e = np.array([-n[1], n[0]])
    if np.dot(g['tangent'], [-g['front'][1], g['front'][0]]) < 0:
        e = -e
    return dict(g, front=n, tangent=e, front_yaw_deg=float(yaw))


def estimate(g, points, obs):
    """PCA axial evidence + per-baseline V1 directional evidence with capped influence."""
    pts = np.asarray(points)[:, :2]
    # Uniform spatial sampling limits the influence of repeated depth measurements.
    pts = np.unique(np.rint(pts / .05), axis=0) * .05
    if len(pts) < 3:
        return dict(yaw=g['front_yaw_deg'], reason='insufficient_geometry')
    eig, vec = np.linalg.eigh(np.cov(pts.T))
    n = vec[:, 0] if g['size'][0] >= g['size'][1] else vec[:, 1]
    axis = math.atan2(n[1], n[0])
    anis = float((eig[1]-eig[0]) / max(eig.sum(), 1e-10))
    span = np.ptp(pts @ vec, axis=0)
    coverage = float(np.prod(np.minimum(1., np.sort(span)/np.sort(g['size'][:2]))))
    # A small, partial patch cannot determine the long axis of the full object.
    wg = anis * coverage
    # Retain one observation for each one-step physical baseline. Do not count
    # turns in place or repeated crops as independent support.
    reps = []
    for r in sorted(obs, key=lambda r: (-r['quality'], -r['t'])):
        if r['yaw'] is not None and r['quality'] > 0 and all(
                math.dist(r['xy'], p['xy']) >= .25-1.e-5 for p in reps):
            reps.append(r)
    if not reps:
        return dict(yaw=g['front_yaw_deg'], reason='no_direction')
    # Directional and axial cosine terms on S1. Front sign comes only from semantics.
    a = np.radians(np.arange(-180., 180.))
    w = np.array([r['quality'] for r in reps])
    y = np.radians([r['yaw'] for r in reps])
    v = (w * np.exp(1j*y)).sum()
    resultant = float(abs(v)/w.sum())
    score = wg*np.cos(2*(a-axis)) + np.real(v*np.exp(-1j*a))
    best = int(np.argmax(score))
    opposite = (best + 180) % 360
    return dict(yaw=float(best-180), reason='fused', support=[r['t'] for r in reps],
                resultant=resultant, geometry_weight=wg, semantic_weight=float(w.sum()),
                axis_deg=math.degrees(axis), opposite_margin=float(score[best]-score[opposite]),
                coverage=coverage, anisotropy=anis)


def weight(box, score, flag):
    """Square-root image fraction and detector support. Flag is only an existence gate."""
    x0,y0,x1,y1 = box
    return float(score * math.sqrt((x1-x0)*(y1-y0)/(640.*480.))) if flag >= .5 else 0.
