"""Optional live bridge from a committed native yes to the existing dual-surface dock.

No review or image is manufactured.  The current mask must own a live native
write, and an earlier independently posed measurement must support it in both
directions.  A failed association leaves the original controller in charge.
"""
from collections import deque
from copy import copy
from dataclasses import dataclass

import numpy as np

import ch4_assoc_policy as assoc
import ch4_conflict_live as conflict
import ch4_evidence as ev
import ch4_joint_live as joint
import ch4_native_guard as guard
import ch4_reconcile as rec
import ch4_revoke_live as revoke
from ch4_sector_live import route


@dataclass(frozen=True)
class Certificate:
    key: str
    serial: int
    native_t: int
    history_t: int
    floor_id: int
    category: str
    standalone: bool


def committed(receipt, rows, t):
    """No receipt reuse, no category-only match and no ambiguous live goals."""
    if not receipt:
        return
    writes = [q for q in receipt['queries'] if q['result'] == 'committed'
              and q['asked'] and q['appended'] > 0 and q.get('cells', 0) >= revoke.MIN]
    yes = [r for r in rows if r['t'] == t and r['vote'] == 'yes']
    if len(writes) == len(yes) == 1 and receipt['live_ids'] == [writes[0]['id']]:
        return writes[0], yes[0]


def paired_surface(anchor, current, prior):
    details, pairs, views = ev.history_link(anchor, current)
    if details['status'] != 'linked':
        return None, details
    support = ev.support(prior, current)
    details['prior'] = support
    if support['status'] != 'linked':
        return None, dict(details, reason='prior_not_linked')
    cloud = assoc.shared_cloud(views, details, pairs)
    if len(ev.compress(cloud)) < revoke.MIN or not np.isfinite(cloud).all():
        return None, dict(details, reason='sparse_shared')
    return cloud, details


def measured_bounds(points, pose, f):
    """Only the measured extent is needed to allocate a native stand grid."""
    lo, hi = points.min(axis=0), points.max(axis=0)
    return dict(center=np.median(points[:, :2], axis=0), height=float(pose[2]),
                bottom_z_m=float(lo[2]), size=np.maximum(hi-lo, route.CELL).tolist(),
                focal=f, tangent=np.array([1., 0.]), front=np.array([0., 1.]))


class Controller(joint.Controller):
    bridge = None

    def decide(self):
        p = self.policy
        owner = (id(self.floor), p._target_object)
        if getattr(self, '_owner', None) != owner:
            self._owner = owner
            self._past = deque(maxlen=12)
            self.bridge = None
        self._write = committed(getattr(p, '_binding_receipt', None), self.bank, self.t)
        before = self.phase
        self._prior = None
        if self._write and before in ('plan', 'trip', 'repair'):
            self._prior = self.points.copy()
        # Native conflict, rejection and stair guards run before a handoff.
        action = super().decide()
        if before == self.phase == 'native' and action is None and self._write:
            if self._take(standalone=True):
                return self.begin_dock()
        if self.phase == 'native' and len(self.boxes) == 1:
            view = ev.observation(self.frames[-1], self.boxes[0], self.f)
            if view is not None:
                self._past.append(ev.TriggerView('', id(self.floor), self.t, 0, view))
        return action

    def advance(self):
        if (self.phase in ('plan', 'repair', 'trip') and self._prior is not None
                and self._take(standalone=False)):
            return self.begin_dock()
        return super().advance()

    def _take(self, standalone):
        write, row = self._write
        self._write = None
        prior, self._prior = self._prior, None
        p = self.policy
        idx, current = row['idx'], row['view']

        def reject(reason, **extra):
            self.log('native_joint_deferred', reason=reason, serial=write['id'], **extra)
            return False

        if (not p._done_initializing or not p._climb_stair_over
                or p._obstacle_map._look_for_downstair_flag or self.t >= 499
                or self._pending_reconciliation is not None
                or not p._object_map.has_object(p._target_object)
                or not route.inside(route.cell(self.xy))):
            return reject('not_available')
        if standalone and getattr(self, '_approach_trace', None) is None:
            return reject('native_not_approaching')
        digest = rec.digest(rec.outline(self.rgb, self.boxes[idx]['mask']))
        if digest != write['mask_digest']:
            return reject('mask_mismatch')
        store = conflict.book(p)
        native = revoke.native_surface(current, p._camera_height)
        live = conflict.binding.measured(p._object_map.clouds[p._target_object])
        link = conflict.overlap(native, live)
        if not link or store.matches(native) or any(conflict.overlap(native, r.tree.data)
                                                    for r in self.ledger()):
            return reject('disputed_or_expired', binding=link)
        # A preview must not update last_target_coord or consume a policy RNG draw.
        goal = copy(p._object_map).get_best_object(p._target_object, self.xy)
        if (goal is None or not np.isfinite(goal[:2]).all() or guard._retirement(p, self.xy, goal[:2])
                or np.linalg.norm(native[:, :2]-goal[:2], axis=1).min() > revoke.TAU
                or any(np.linalg.norm(c-goal[:2]) < .45 and self.t-t < 20 for c,t in self.negative)):
            return reject('unbound_goal', goal=goal)
        if standalone:
            anchors = list(reversed(self._past))
        else:
            if self._tracker_index != idx or self.track in store.pending:
                return reject('tracker_or_dispute')
            a = self.trigger_geometry
            anchors = [a] if a is not None and a.track == self.track else []
        trials = []
        for anchor in anchors:
            if anchor.floor_id != id(self.floor) or not 0 < self.t-anchor.t <= 96:
                continue
            base = ev.signal._reduced(rec.points(anchor.view)) if standalone else prior
            shared, stats = paired_surface(anchor, current, base)
            trials.append(stats)
            if shared is None:
                continue
            others = [ev.support(base, ev.observation(self.frames[-1], box, self.f))
                      for j, box in enumerate(self.boxes) if j != idx]
            if any(s['possible'] or not s.get('current') for s in others):
                return reject('other_mask_possible')
            break
        else:
            return reject('no_independent_link', trials=trials)
        if standalone:
            self.track = 'native-'+str(write['id'])
            self.round = 0
            self.begin, self.available = self.t, min(96, 499-self.t)
            self.g = measured_bounds(shared, current['pose'], self.f)
            self.points = base
            self.stalled = []
        self.shared = shared
        key = f"native/{write['id']}/{anchor.t}/{self.t}/{digest}"
        self.plan_doc = self.bridge = Certificate(key, write['id'], self.t, anchor.t,
                                                  id(self.floor), p._target_object, standalone)
        self.accepted = (self.track, key, self.round)
        self.authorized = True
        self.preparing = self.relax = False
        self.queue = []
        self.pending = self.cached = None
        # The old grid was for approaching a different observation station.
        # Dock intersects its mask with a freshly certified body grid before use.
        self.free = np.ones((route.N, route.N), dtype=bool)
        self.log('native_joint_certificate', track=self.track, key=key, serial=write['id'],
                 source_t=anchor.t, idx=idx, digest=digest, native_goal=goal,
                 standalone=standalone, history_points=len(base), tracked_points=len(self.points),
                 shared_points=len(shared), association=stats, binding=link)
        return True

    def dock(self):
        cert = self.bridge
        if cert is not None:
            p = self.policy
            if (cert.floor_id != id(self.floor) or cert.category != p._target_object
                    or not p._object_map.has_object(p._target_object)):
                return self.finish('native_withdrawn')
            raw = p._object_map.clouds[p._target_object]
            measured = conflict.binding.measured(raw)
            projected = ev.compress(self.shared)
            projected[:, 2] += p._camera_height-self.frames[-1][0][2]
            if not conflict.overlap(projected, measured) or conflict.book(p).matches(projected):
                return self.finish('lost_native_support')
            if any(r['t'] == self.t and r['vote'] == 'no' and
                   ev.support(self.shared, r['view'])['status'] == 'linked' for r in self.bank):
                return self.finish('opposing_native_vote')
            self.log('native_joint_live', key=cert.key, track=self.track, measured=len(measured))
        return super().dock()

    def archive(self):
        if self.bridge is None or not self.bridge.standalone:
            super().archive()

    def finish(self, reason):
        try:
            return super().finish(reason)
        finally:
            self.bridge = None


def install(dst):
    conflict.binding.install(dst, binder=conflict.Binder(), controller_type=Controller)
