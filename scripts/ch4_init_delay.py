"""Defer active motion only during the native birth panorama.

Controller.step and the reconciliation wrapper still run on every observation.
Only fresh detections can trigger movement after release. A scan-time cloud can
support a new detection through the regular geometric association checks.
"""
import numpy as np

import ch4_live_signal as geometry
import ch4_name_live as naming
import ch4_reconcile


def retain(signal, frame, rgb, boxes, t):
    """The passive history writes in LiveSignal.propose, without trying a view."""
    # Same bounded context as the standard size prior. No scan photo is added to
    # the designated semantic verification set, or used as a current detection.
    signal.rgb.append(np.ascontiguousarray(rgb[:, :, :3], dtype='uint8').copy())
    saved = 0
    for i, box in enumerate(boxes):
        if box.get('mask') is None or not geometry.usable_pixel_box(np.rint(box['box']).astype(int).tolist()):
            continue
        mask = geometry._surface(frame, box)
        if mask is None:
            continue
        points = geometry._reduced(geometry._points(frame, mask))
        if len(points) >= 6:
            signal.bank.append((int(t), i, points))
            saved += 1
    return saved


class Controller(naming.Controller):
    # A controller belongs to one episode. Floor transitions can set the
    # native flag back to False; never gate those scans in this experiment.
    birth_released = False

    def decide(self):
        if not self.birth_released:
            p = self.policy
            scan_step = int(p._initialize_step)
            if not p._done_initializing:
                saved = retain(self.signal, self.frames[-1], self.rgb, self.boxes, self.t)
                self.log('init_delay_hold', scan_step=scan_step, floor=p._cur_floor_index,
                         n_boxes=len(self.boxes), retained=saved, bank_size=len(self.signal.bank))
                return None  # Run the real native branch, including its counter update.
            self.birth_released = True
            self.log('init_delay_release', scan_step=scan_step, floor=p._cur_floor_index,
                     native_cloud=bool(p._object_map.has_object(p._target_object)),
                     bank_size=len(self.signal.bank))
        return super().decide()


def install(dst):
    ch4_reconcile.install(dst, use_latest=True, controller_type=Controller)
