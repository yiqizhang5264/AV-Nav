"""Causal local ground support and instance-to-free-space association.

The walking datum and the visible floor mesh need not coincide. No estimated
ground height is allowed to move the camera, erase a hit or open a path.
"""
import math
import numpy as np
from scipy import ndimage as ndi


TOL = .035


def ground_patch(samples, walked, body, cell, radius, report):
    """Recover an observed horizontal sheet connected to measured body footprints.

    One vote per XY cell prevents a close-up from dominating the estimate.
    A distinct level cannot be promoted solely because it is large or flat.
    """
    result = np.zeros_like(walked)
    meta = dict(status='no_returns', corrected_cells=0, residual_limit_m=TOL)
    report['ground'] = meta
    if not samples:
        return result
    rows = np.concatenate(samples)
    keys = np.ravel_multi_index(rows[:, :2].astype(int).T, walked.shape)
    order = np.lexsort((rows[:, 2], keys))
    ids, start, count = np.unique(keys[order], return_index=True, return_counts=True)
    height = np.full(walked.shape, np.inf)
    height.flat[ids] = rows[order[start + (count-1)//2], 2]
    # Reject isolated returns and vertical edges. Do not interpolate holes.
    filled = np.isfinite(height) & ~body
    neighbours = ndi.convolve(filled.astype(np.int16), np.ones((3, 3), int), mode='constant')
    mid = ndi.median_filter(height, size=3, mode='constant', cval=np.inf)
    dense = filled & (neighbours >= 5) & (height <= mid+TOL) & (height >= mid-TOL)
    anchor = dense & walked
    meta.update(anchor_cells=int(anchor.sum()), status='insufficient_anchors')
    minimum = int(math.ceil(math.pi*(radius/cell)**2))
    if anchor.sum() < max(5, minimum//4):
        return result
    level = float(np.median(height[anchor]))
    aligned = dense & (np.abs(height-level) <= TOL)
    votes = int((aligned & walked).sum())
    meta.update(offset_m=level, inliers=votes)
    if votes * 3 < 2 * anchor.sum():
        meta['status'] = 'conflicting_levels'
        return result
    if abs(level) <= TOL:
        meta['status'] = 'nominal'
        return result
    islands, n = ndi.label(aligned)
    area = np.bincount(islands.ravel(), minlength=n+1)
    footprint = np.bincount(islands[walked], minlength=n+1)
    use = (area >= minimum) & (footprint >= 5)
    use[0] = False
    result = use[islands]
    meta.update(status='anchored' if result.any() else 'isolated',
                patches=int(use.sum()), corrected_cells=int(result.sum()))
    return result


def sight_regions(vol, g, road, split, here, start, ok, report, cell, radius, limit):
    """Assign a preference from visible instance surfaces before stance filtering.

    Score a fixed area of the most strongly associated road in each component.
    A room can have a visible instance and still have zero standing locations.
    A station across an open door competes only with observed line of sight.
    """
    groups, proxy = vol.support(g)
    visible = np.zeros_like(road)
    stats = {}
    report['instance_regions'] = stats
    if proxy or not groups:
        report['region_source'] = 'no_instance_support'
        return 0, visible
    report['region_source'] = 'measured_surface_rays'
    ids = np.argwhere(road & ((split > 0) | vol.footsteps))
    xy = vol.origin[:2] + ids*cell
    xy[(ids == here).all(1)] = start
    d = np.linalg.norm(xy-vol.center, axis=1)
    keep = (d <= limit) & (d > .5)
    ids, xy, d = ids[keep], xy[keep], d[keep]
    labels = split[tuple(ids.T)]
    strength = np.ones(len(ids))
    blocked = np.zeros(len(ids), bool)
    for a in range(0, len(ids), 128):
        sl = slice(a, a+128)
        cam = np.column_stack((xy[sl], np.full(len(xy[sl]), vol.h)))
        for points in groups:
            rays = (points[None, :, :] - cam[:, None, :]).reshape(-1, 3)
            hit, unknown = vol.trace(np.repeat(cam, len(points), 0), rays, g)
            blocked[sl] |= hit.reshape(len(cam), -1).all(1)
            fraction = (~(hit | unknown)).reshape(len(cam), -1).mean(1)
            strength[sl] = np.minimum(strength[sl], fraction)
    valid = strength > 0
    visible[tuple(ids[valid].T)] = True
    can_stand = ok[tuple(ids.T)]
    # The inverse range gives nearby, well-supported free space more weight.
    # Limit each room's contribution to one robot footprint.
    mass = strength / np.maximum(d, cell)
    count = int(math.ceil(math.pi*(radius/cell)**2))
    preferred, best = 0, 0.
    for j in np.unique(labels):
        in_room = labels == j
        score = float(np.sort(mass[in_room])[-count:].sum()/count)
        stats[str(int(j))] = dict(road=int(in_room.sum()), visible=int((in_room & valid).sum()),
            blocked=int((in_room & blocked).sum()), unknown=int((in_room & ~blocked & ~valid).sum()),
            supported=int((in_room & can_stand).sum()), usable=int((in_room & can_stand & valid).sum()),
            score=score)
        if j and score > best:
            preferred, best = int(j), score
    return preferred, visible
