"""Controller-independent round gate. One object per instance, angles in degrees.
The caller runs navigation, verifies association, actual angle and visibility, and
keeps the 3D history. This gate manages saved frame IDs, not navigation or VLMs.
"""
import math

ANGLES = (-45, 0, 45)


def xy(center):
    p = tuple(float(x) for x in center)
    if len(p) != 2 or not all(map(math.isfinite, p)):
        raise ValueError('finite floor coordinates required')
    return p


def displacement(before, after, anchor):
    """Distances in metres, not errors relative to ground truth."""
    new = xy(after)
    return math.dist(xy(before), new), math.dist(xy(anchor), new)


class ReviewRounds:
    """Recompute the three candidates on restart; keep geometric evidence externally.
    The threshold is a study parameter; there is no validated default.
    """
    def __init__(self, center, *, threshold_m, cumulative=True):
        if not math.isfinite(threshold_m) or threshold_m <= 0:
            raise ValueError('positive threshold needed')
        self.center = self.anchor = xy(center)
        self.threshold = threshold_m
        self.cumulative = cumulative
        self.round = 1
        self.state = 'collect'
        self.images = {}
        self.attempts = {}
        self.seen = set()
        self.log = []

    @property
    def pending(self):
        return tuple(a for a in ANGLES if a not in self.images)

    def record(self, angle, frame, new_center, *, reliable, valid):
        """Report one attempt. Only reliable evidence may update the center.
        valid refers to the actual photo and pose, not the proposed station.
        An unusable photo may supply a reliable partial measurement.
        """
        if self.state != 'collect' or angle not in self.pending:
            raise ValueError('not a pending angle in an open round')
        if frame is not None and frame in self.seen:
            raise ValueError('frame already used')
        if frame is None and (reliable or valid):
            raise ValueError('missing frame')
        nxt = xy(new_center) if reliable else self.center
        step, drift = displacement(self.center, nxt, self.anchor)
        large = max(step, drift if self.cumulative else 0.) >= self.threshold
        row = dict(round=self.round, angle=angle, frame=frame, before=self.center,
                   after=nxt, step_m=step, drift_m=drift, large=large,
                   valid=valid, reliable=reliable)
        self.center = nxt
        if frame is not None:
            self.seen.add(frame)
        self.attempts[angle] = self.attempts.get(angle, 0) + 1
        if reliable and large and self.round < 3:
            self.round += 1
            self.anchor = nxt
            self.images.clear()
            self.attempts.clear()
            outcome = 'restart'
        elif not valid:
            if self.attempts[angle] >= 2:
                self.state = 'incomplete'
            outcome = 'retry' if self.state == 'collect' else self.state
        else:
            self.images[angle] = frame
            if not self.pending:
                self.state = 'recheck'
            outcome = self.state
        self.log.append(dict(row, outcome=outcome, pending=self.pending))
        return outcome

    def finish(self, revalidated):
        """Only a complete, same-round trio rechecked against final geometry is exportable.
        Pass the IDs of all frames independently revalidated in this round.
        """
        if self.state != 'recheck':
            raise ValueError('not ready for final check')
        if set(revalidated) != set(self.images.values()):
            self.state = 'incomplete'
            return ()
        self.state = 'ready'
        return tuple(self.images[a] for a in ANGLES)
