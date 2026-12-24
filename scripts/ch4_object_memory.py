"""Episode-level budgets for active observation only.

Keep only SAM-supported trigger measurements.  Neither inferred extents nor
native object-map goals can establish identity.  Floor-local map origins may
change during an episode, so all heights in this memory are episode heights.
"""
from dataclasses import dataclass
import math
import numpy as np


@dataclass
class Entry:
    track: str
    boxes: set
    xy: np.ndarray
    t: int
    rounds: int
    anchors: tuple


class ObjectMemory:
    def __init__(self):
        self.records = {}
        self.rejected = {}

    def reject(self, track, t, target):
        """Called immediately before controller.finish(), which archives the seed."""
        self.rejected[target, track] = t
        return dict(track=track, target=target, rejected_at=t, scope='active_review_only')

    def archive(self, target, budget, trigger, origin_z):
        from ch4_evidence import compress, spatial
        key = target, budget.track
        old = self.records.get(key)
        anchors = old.anchors if old else ()
        if trigger is not None and trigger.track == budget.track:
            # Use the original measured partial surface, never the post-trip union.
            p = spatial.photo_cloud(trigger.view)[0]
            p[:, 2] += origin_z
            p = compress(p)
            if len(p):
                anchors = (*anchors, p)
        rounds = max(budget.rounds, old.rounds if old else 0)
        self.records[key] = Entry(budget.track, set(budget.boxes), budget.xy.copy(),
                                  budget.t, rounds, anchors)
        return dict(track=budget.track, target=target, rounds=rounds,
                    rejected=key in self.rejected, origin_z=origin_z,
                    bounds=[[a.min(0).tolist(), a.max(0).tolist()] for a in anchors])

    def blocked(self, target, track, xy, t):
        key = target, track
        if key in self.rejected:
            return 'object_review_rejected'
        old = self.records.get(key)
        if old:
            if old.rounds >= 3:
                return 'object_round_limit'
            if t-old.t < 20 or math.dist(xy, old.xy) < .5:
                return 'no_new_baseline'
        return None

    def lookup(self, target, frame, mask, points, origin_z, focal, t):
        """Find a unique measured match before requesting any size estimate."""
        from ch4_evidence import support
        pose, axes, depth = frame
        shift = np.array([0., 0., origin_z])
        view = dict(pose=pose+shift, axes=axes, depth=depth, mask=mask, f=focal)
        lo, hi = points.min(0)+shift-.08, points.max(0)+shift+.08
        matches, scores = [], {}
        for (category, track), entry in self.records.items():
            if category != target:
                continue
            # Broad phase only. Actual identity requires depth reprojection and
            # reverse surface coverage; a nearby centroid is never sufficient.
            if not any((a.max(0) >= lo).all() and (a.min(0) <= hi).all()
                       for a in entry.anchors):
                continue
            rows = [support(a, view) for a in entry.anchors]
            scores[track] = rows
            if any(s['status']=='conflict' for s in rows):
                continue
            if any(s['status']=='linked' and min(s['coverage']) >= .20 for s in rows):
                matches.append(entry)
        if len(matches) != 1:
            # An ambiguous association is not a negative label.
            return dict(track=None, scores=scores,
                        status='ambiguous' if matches else 'unmatched', blocked=None)
        old = matches[0]
        return dict(track=old.track, scores=scores, status='linked', rounds=old.rounds,
                    blocked=self.blocked(target, old.track, pose[:2], t))

    def resolve(self, target, candidate, previous, why, xy, t):
        """Respect existing local vetoes and carry budgets across map resets."""
        match = candidate.get('object_match', {})
        track = match.get('track')
        if match.get('status') == 'ambiguous' or (previous and track and previous.track != track):
            return None, 'ambiguous_history'
        if why:
            return previous, why
        if not track and previous:
            track = previous.track
        if track is None:
            return None, None
        # A local record can be stale when the robot revisits an earlier floor.
        entry = self.records.get((target, track), previous)
        return entry, self.blocked(target, track, xy, t)
