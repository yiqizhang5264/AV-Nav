"""Decision-only factors for the regional search experiment. No task IDs or privileged inputs."""
import math
import numpy as np
from scipy import ndimage

CONFIG = dict(min_depth=.5, max_depth=5., hfov=79., bottom=.44, top=2.,
              match=.5, arrived=.5, horizon=12, stall=6, progress=.125)


def vocabulary(names, attributes, weights):
    """Use the policy's own goal-conditioned room weights, including unlisted rooms."""
    labels = list(names)
    extra, prior = [], {}
    for i, (name, w) in enumerate(zip(attributes, weights)):
        key = name.strip().lower().replace('dinning room', 'dining room')
        index = {s.strip().lower(): j for j, s in enumerate(labels)}
        if key not in index:
            extra.append(i)
            labels.append(name)
        k = index.get(key, len(labels)-1)
        prior[k] = prior.get(k, 0.) + float(w)
    p = np.array([prior.get(i, 0.) for i in range(len(labels))])
    if not np.all(np.isfinite(p)) or np.any(p < 0.) or p.sum() <= 0:
        raise ValueError('invalid target-room distribution')
    return labels, extra, p/p.sum()


def columns(coords, keys, book, text, voxel):
    """One unit of mass per occupied XY column. Split its vote over heights and scales."""
    nclass = len(text)
    if not len(coords):
        return np.empty((0, 2)), np.empty((0, nclass))
    ids, inverse = np.unique(keys.ravel(), return_inverse=True)
    feat = np.asarray(book[ids], dtype=np.float32)
    text = np.asarray(text, dtype=np.float32)
    norm = np.linalg.norm(text, axis=1)
    if not np.all(norm > 0):
        raise ValueError('empty text vectors')
    # Cosine argmax: the image norm is independent of the text row.
    cls = (feat @ (text/norm[:, None]).T).argmax(1)
    cls[(ids == 0) | ~(np.linalg.norm(feat, axis=1) > 0)] = -1
    votes = cls[inverse].reshape(keys.shape)
    mass = (votes[:, :, None] == np.arange(nclass)[None, None, :]).sum(1)
    keep = mass.sum(1) > 0
    mass = mass[keep]
    xy = coords[keep, :2]
    pos, inv = np.unique(xy, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    count = np.bincount(inv)
    post = np.zeros((len(pos), nclass))
    np.add.at(post, inv, mass/mass.sum(1, keepdims=True))
    return pos, post / count[:, None]


def region(origin, yaw, grid, cols, posterior, weights, voxel):
    """Connected sector of observed space and its first occupied boundary, on this floor."""
    ppm = float(grid.pixels_per_meter)
    u, v = grid._xy_to_px(np.asarray(origin)[None, :2])[0]
    r = math.ceil(CONFIG['max_depth']*ppm)
    h, w = grid._map.shape
    empty = dict(relevance=0., support=0, free_m2=0., distribution=None)
    if not (0 <= v < h and 0 <= u < w):
        return empty
    row, col = max(v-r, 0), max(u-r, 0)
    roi = np.s_[row:min(v+r+1,h), col:min(u+r+1,w)]
    occupied = grid._map[roi] != 0
    known = grid.explored_area[roi] != 0
    i, j = np.ogrid[:occupied.shape[0], :occupied.shape[1]]
    x, y = (i + row - v)/ppm, (u - j - col)/ppm
    dist = np.hypot(x,y)
    aperture = math.cos(math.radians(CONFIG['hfov']/2))
    sector = ((x*math.cos(yaw) + y*math.sin(yaw)) >= dist*aperture)
    # The seam of a frontier can be one cell beyond explored space. Anchor
    # on the nearest known free pixel, and never traverse an unknown cell.
    valid = (dist <= CONFIG['max_depth']) & (sector | (dist <= CONFIG['min_depth']))
    free = valid & known & ~occupied
    seeds = np.where(free & (dist <= CONFIG['match']), dist, np.inf)
    k = seeds.argmin()
    if not np.isfinite(seeds.flat[k]):
        return empty
    labels, _ = ndimage.label(free)
    inside = labels == labels.flat[k]
    # The mapper erases robot-radius padding from explored_area. Include
    # surfaces across that band, without crossing an occupied pixel.
    pad = valid & ~occupied & (grid._navigable_map[roi] == 0)
    band = ndimage.binary_dilation(inside, iterations=max(1,grid._navigable_kernel.shape[0]//2),
                                   mask=pad | inside)
    boundary = occupied & ndimage.binary_dilation(band)
    support = valid & sector & (dist >= CONFIG['min_depth']) & (inside | boundary)
    out = dict(empty, free_m2=float((inside & sector).sum()/ppm**2))
    if not len(cols):
        return out
    uv = grid._xy_to_px(cols)
    a, b = uv[:,1]-row, uv[:,0]-col
    ok = np.flatnonzero((a >= 0) & (b >= 0) & (a < support.shape[0]) & (b < support.shape[1]))
    idx = ok[support[a[ok], b[ok]]]
    if not len(idx):
        return out
    distribution = posterior[idx].mean(axis=0)
    # Shrink weak evidence toward no bonus, with one near-range footprint.
    area = len(idx)*voxel**2
    confidence = area/(area+CONFIG['min_depth']**2)
    return dict(out, relevance=float(confidence * (distribution @ weights)),
                distribution=distribution.tolist(), support=len(idx), reliability=confidence)


class Commitment:
    """Finite, non-renewable lock on a live frontier. No action or goal overrides."""
    def __init__(self):
        self.anchor = None
        self.last = -2
        self.floor = None

    def choose(self, t, floor, ego, pts, preferred, rejected, cyclic):
        pts = np.asarray(pts)
        reason = 'new'
        if self.anchor is not None:
            delta = np.linalg.norm(pts-self.anchor, axis=1)
            j = int(delta.argmin())
            d = float(np.linalg.norm(ego-self.anchor))
            if floor is not self.floor or t != self.last + 1:
                reason = 'interrupted'
            elif t - self.start >= CONFIG['horizon']:
                reason = 'expired'
            elif delta[j] > CONFIG['match']:
                reason = 'frontier_gone'
            elif d <= CONFIG['arrived'] or np.linalg.norm(ego-pts[j]) <= CONFIG['arrived']:
                reason = 'near'
            elif any(np.array_equal(pts[j], x) for x in rejected) or cyclic(pts[j]):
                reason = 'blocked'
            else:
                if d <= self.best - CONFIG['progress']:
                    self.best, self.progress = d, t
                if t - self.progress < CONFIG['stall']:
                    self.last = t
                    return j, 'retained' if j != preferred else 'agreement'
                reason = 'no_progress'
        # A commitment cannot keep itself alive just because the planner
        # chose it again. Arm only on entering a different frontier.
        point = pts[preferred]
        fresh = (self.anchor is None or reason == 'interrupted'
                 or np.linalg.norm(point-self.anchor) > CONFIG['match'])
        if fresh:
            self.anchor = point.copy()
            self.floor = floor
            self.best = float(np.linalg.norm(ego-point))
            self.progress = self.start = t
        self.last = t
        return preferred, reason
