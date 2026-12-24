"""Opt-in review arbitration. Only active observation can consume a rejection."""
import math
import numpy as np
import ch4_key_view as key


DEPTH_SUPPORT = .9985


def current_yolo(capture, t, rgb):
    """None means no certified inference. [] means a completed target-class miss."""
    if capture is None:
        return None
    step, image, detections = capture
    if step != t or not np.array_equal(image, rgb):
        return None
    return detections


def miss_reason(check, projection, yolo, boxes):
    """The absence of a SAM mask is not itself an observation of absence."""
    if yolo is None:
        return 'unverified_detector'
    if not projection or not check.get('geometry_before_binding'):
        return 'framing'
    if check.get('n', 0) <= 0 or check.get('in_frame') != 1:
        return 'incomplete_history'
    if not check['legacy']['valid']:
        return 'legacy_visibility'
    if not DEPTH_SUPPORT <= check['supported'] <= 1.:
        return 'depth'
    # Preserve even a weak overlapping detection. A different object elsewhere
    # in the same image must not become the current object's identity.
    left, top, right, bottom = projection['bbox']
    if not (0 <= left < right <= 640 and 0 <= top < bottom <= 480):
        return 'bad_projection'
    for group, reason in ((yolo, 'yolo_candidate'), (boxes, 'conflicting_candidate')):
        for obj in group:
            a, b, c, d = obj['box']
            if not (0 <= a < c <= 640 and 0 <= b < d <= 480 and math.isfinite(obj['score'])):
                return 'ambiguous_box'
            if min(right,c) > max(left,a) and min(bottom,d) > max(top,b):
                return reason
    return 'observed_no_target'


class Controller(key.Controller):
    review_guard = True

    def reject_empty_station(self, check, projection):
        result = miss_reason(check, projection, self.yolo_boxes, self.boxes)
        self.log('review_exit_check', track=self.track, rid=self.round, result=result,
                 support=check.get('supported'), threshold=DEPTH_SUPPORT)
        if result != 'observed_no_target':
            return False
        self.log('object_rejected', **self.object_memory.reject(self.track,self.t,self.target))
        return True


def install(dst):
    key.oc.reconcile.install(dst, use_latest=True, controller_type=Controller)
