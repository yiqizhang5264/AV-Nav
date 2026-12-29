"""Opt-in: hand a verified rejection to the native category point map.

No simulator labels or replay. A review-only miss, provisional prefix answer
and failed correspondence cannot remove a navigation point. Coordinates here
are measured surfaces, never a radius around a predicted object centre.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree

import ch4_evidence as evidence
import ch4_multi_live as multi
import ch4_reconcile as reconcile

TAU = .08  # same measured-surface tolerance as ch4_assoc and ch4_reconcile
MIN = 24


def native_surface(view, height):
    xyz = reconcile.points(view)
    xyz[:, 2] += height - view['pose'][2]
    return evidence.compress(xyz)


def near(points, tree):
    return np.isfinite(tree.query(points[:, :3], distance_upper_bound=TAU)[0])


@dataclass(eq=False)
class Rejected:
    track: str
    t: int
    samples: np.ndarray
    poses: np.ndarray
    tree: object

    @classmethod
    def from_views(cls, track, t, views, height):
        samples = evidence.compress(np.vstack([reconcile.points(v) for v in views]))
        xyz = evidence.compress(np.vstack([native_surface(v,height) for v in views]))
        if min(len(samples),len(xyz)) < MIN:
            return None
        return cls(track, t, samples, np.array([v['pose'] for v in views]), cKDTree(xyz))


def recoverable(records, rows, t):
    """Accept only a later, independently seen, uniquely bound semantic yes."""
    current = [r for r in rows if r['t']==t]
    if not records or not current:
        return None
    matches = []
    for row in current:
        view = row['view']
        scores = [evidence.support(r.samples, view) for r in records]
        candidates = [i for i,s in enumerate(scores) if s['possible']]
        if len(candidates)!=1:
            continue
        i = candidates[0]
        rec = records[i]
        if (rec.t>=t or scores[i]['status']!='linked' or scores[i]['coverage'][1]<=.5
                or evidence.edge(view['mask'])
                or np.min(np.linalg.norm(rec.poses[:,:2]-view['pose'][:2], axis=1))<.25-1e-5):
            continue
        if any(other is not row and evidence.support(rec.samples,other['view'])['possible']
               for other in current):
            continue
        if row['vote']=='yes':
            matches.append(rec)
    return matches[0] if len(matches)==1 else None


def filter_cloud(cloud, records, anchors=()):
    """On mixed handback, distinguish contradicted, supported and unbound history.

    Rebind to measured native positives only if a distinct verified alternative
    actually exists in the same native map. No permanent ban on unbound points.
    """
    blocked = np.zeros(len(cloud),bool)
    for r in records:
        blocked |= near(cloud, r.tree)
    keep = ~blocked
    used = []
    if anchors and len(evidence.compress(cloud[blocked,:3]))>=MIN:
        supported = np.zeros(len(cloud),bool)
        for t, xyz in anchors:
            if len(xyz)<MIN or any(near(xyz,r.tree).sum()>=MIN for r in records):
                continue
            matched = near(cloud,cKDTree(xyz)) & ~blocked
            if len(evidence.compress(cloud[matched,:3]))>=MIN:
                supported |= matched
                used.append(t)
        if used:
            keep = supported
    return keep, blocked, used


def invalidate(p):
    p._object_map.last_target_coord = None
    p._last_object_goal = None
    p.navigation_steps = 0
    p._try_to_navigate_step = 0
    p.min_distance_xy = np.inf


class Controller(multi.Controller):
    def ledger(self):
        # by_floor keeps a strong reference to each obstacle map.
        if not hasattr(self,'_rejections'):
            self._rejections = {}
        return self._rejections.setdefault((id(self.floor),self.policy._target_object), [])

    def finish(self, reason):
        # finish is reached only for a terminal review; a partial negative
        # from assess(prefix_order=...) is deliberately not acted on.
        if reason=='semantic_negative' and self.verification_t==self.t and self.exposures:
            views = [self.captures[s['t']][1] for s in self.exposures]
            rec = Rejected.from_views(self.track,self.t,views,self.policy._camera_height)
            if rec is not None:
                self.ledger().append(rec)
                self.log('navigation_rejection', track=self.track, views=[s['t'] for s in self.exposures],
                         points=len(rec.samples), floor=self.policy._cur_floor_index)
                self.screen(handback=True)
        return super().finish(reason)

    def screen(self, handback=False):
        p = self.policy
        m, name = p._object_map, p._target_object
        ledger = self.ledger()
        if not ledger:
            return
        if not m.has_object(name):
            if handback or m.last_target_coord is not None:
                invalidate(p)
                p.fist_detect = True
                p.double_detect = True
            return
        anchors = []
        if handback:
            anchors = [(row['t'], native_surface(row['view'],p._camera_height))
                       for row in self.bank if row['vote']=='yes']
        cloud = m.clouds[name]
        keep, blocked, used = filter_cloud(cloud,ledger,anchors)
        if keep.all() and not handback:
            return
        old = m.last_target_coord
        if old is not None:
            old = old.copy()
        if handback:
            # Offline diagnostics only. Save a single row-aligned receipt for
            # this update, including points held aside without a negative label.
            with (self.dst / f'eligibility_{self.t}.npz').open('xb') as receipt:
                np.savez_compressed(receipt, xyz=cloud[:,:3], blocked=blocked, keep=keep,
                                    evidence=ledger[-1].tree.data)
        m.clouds[name] = cloud[keep].copy()
        reset = handback or not keep.any() or (old is not None and
                not np.any(np.linalg.norm(cloud[keep,:2]-old,axis=1)<1.e-6))
        if reset:
            invalidate(p)
        if not keep.any():
            # Native yes is possible again even if the old category was confirmed.
            p.fist_detect = True
            p.double_detect = True
        self.log('navigation_screen', handback=handback, tracks=[r.track for r in ledger],
                 total=len(keep), rejected=int(blocked.sum()), retained=int(keep.sum()),
                 unbound=int((~keep & ~blocked).sum()), supporting_steps=used,
                 old_goal=old, invalidated=bool(reset))

    def decide(self):
        # Correct.decide has already bound native Qwen responses to this frame.
        # Screen after native writes and before both the preview and actual action.
        ledger = self.ledger()
        rec = recoverable(ledger,self.bank,self.t)
        if rec is not None:
            ledger.remove(rec)
            self.object_memory.rejected.pop((self.target,rec.track),None)
            invalidate(self.policy)
            self.log('navigation_reinstated', track=rec.track, rejected_at=rec.t,
                     reason='new_bound_native_yes')
        self.screen()
        return super().decide()

    def step(self,p,obs):
        action = super().step(p,obs)
        # The older contradiction handler runs *after* decide and can replace
        # the entire point set. Apply the same veto before native execution.
        if action is None and self.ledger():
            self.screen()
        return action


def install(dst):
    reconcile.install(dst,use_latest=True,controller_type=Controller)
