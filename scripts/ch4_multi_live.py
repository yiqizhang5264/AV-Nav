"""Opt-in association of a designated RGB-D exposure with a tracked instance.

Only disambiguate multiple target detections. The tracker must independently
choose the same surface. No change to tracker writes, negative votes or STOP.
"""
import ch4_evidence as evidence
import ch4_name_live as naming
import ch4_reconcile


def associate(history, frame, boxes, focal, tracker):
    """Require an unambiguous bidirectional geometric match, not a top score."""
    views = [evidence.observation(frame, box, focal) for box in boxes]
    scores = [evidence.support(history, view) for view in views]
    strong = [i for i, score in enumerate(scores) if score['status'] == 'linked']
    def reject(why):
        return None, None, dict(reason=why, scores=scores)
    if any(v is None or not s.get('current') for v, s in zip(views, scores)):
        return reject('missing_surface')
    if len(strong) != 1:
        return reject('ambiguous' if strong else 'no_link')
    i = strong[0]
    if any(s['possible'] for j, s in enumerate(scores) if i != j):
        return reject('possible_competitor')
    if tracker != i:
        return reject('tracker_disagreement')
    v = views[i]
    if evidence.edge(v['mask']) or evidence.edge(v['raw_mask']):
        return reject('measured_edge')
    return i, v, dict(reason='unique', scores=scores)


class Controller(naming.Controller):
    def log(self, event, **fields):
        # The live tracker emits this only on a matched RGB-D update.
        if event == 'update':
            self._tracker_index = fields['info'].get('index')
        super().log(event, **fields)

    def decide(self):
        self._tracker_index = None
        self._history = None
        # Freeze the pre-update instance. A plan revision may already incorporate
        # this frame by the time the exposure is checked.
        if self.phase in ('plan', 'trip', 'repair') and len(self.boxes) > 1:
            self._history = (self.track, self.begin, id(self.floor), self.t,
                             self.points.copy())
        try:
            return super().decide()
        finally:
            self._history = None

    def check_framing(self, check, projection):
        result = super().check_framing(check, projection)
        if (len(self.boxes) < 2 or result.get('reason') != 'no_unique_live_mask'
                or not result.get('geometry_before_binding') or self.t in self.captures):
            return result
        snapshot = self._history
        meta = dict(track=self.track, rid=self.round, n_boxes=len(self.boxes),
                    tracker=self._tracker_index)
        if (snapshot is None or snapshot[:4] != (self.track, self.begin, id(self.floor), self.t)
                or self.begin >= self.t or not len(snapshot[-1])):
            self.log('multi_binding', selected=None, reason='no_past_instance', **meta)
            return result
        history = snapshot[-1]
        i, view, proof = associate(history, self.frames[-1], self.boxes, self.f,
                                   self._tracker_index)
        self.log('multi_binding', selected=i, history_points=len(history), **proof, **meta)
        if i is None:
            return result
        # Store the measured surface and the RAW mask for the SAME index.
        # All boxes remain visible to the unchanged station veto and tracker.
        self.captures[self.t] = (evidence.policy.sha(self.rgb.tobytes()), view)
        accepted = dict(result, valid=True, bound_index=i)
        del accepted['reason']
        return accepted


def install(dst):
    ch4_reconcile.install(dst, use_latest=True, controller_type=Controller)
