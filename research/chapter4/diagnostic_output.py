"""Isolated output controls for the frozen, visualized BeliefMapNav v2 deployment.

Call install(mode) once per evaluation process after the native path is set.
The storage-only mode redirects just numbered ITM collage JPEG writes.
The opt-in compact mode preserves upstream policy_info, room and path caches.
"""
import hashlib
import importlib
from pathlib import Path


EXPECTED = {
    "vlfm.policy.itm_policy": "4f12ea61bd85ddc61bbf083a7a930c7d3f911f6177667a2074e1489cc52ac605",
    "vlfm.policy.base_objectnav_policy": "c2e2e89429adff7d9dff88646612b09a66606cde574fae798d9b31e24f3d7a0d",
    "vlfm.mapping.traj_visualizer": "849fd9e46a7929b9182c17015e340f2fe84784bf2db8a21f0702a3ce97f1ef17",
}


def numbered_collage(path):
    p = Path(path)
    return (p.suffix == ".jpg" and p.stem.isdecimal() and
            p.parent.name.isdecimal() and p.parent.parent.name == "merge_images")


class CollageSink:
    """Proxy local to itm_policy; model inputs and every other cv2 writer stay native."""

    def __init__(self, cv):
        self.cv = cv
        self.suppressed = 0

    def __getattr__(self, name):
        return getattr(self.cv, name)

    def imwrite(self, path, image, *args, **kwargs):
        if numbered_collage(path):
            self.suppressed += 1
            return True
        return self.cv.imwrite(path, image, *args, **kwargs)


def compact_info(base, policy, detections, sink):
    """Keep the original public return and native updates used on subsequent steps."""
    import numpy as np

    info = base._get_policy_info(policy, detections)
    if not policy._visualize:
        return info
    if policy.attributes_embeddings is not None:
        result = policy.slam.get_uninspected_points(
            policy.attributes_embeddings, policy.room_embedding, policy.query_probability)
        coords, policy.room_coords, policy.room_categories = result[0], result[5], result[6]
        if len(coords.shape) < 2:
            return info
        if not len(coords) or not len(policy.room_coords):
            # Upstream draw_points uses min/max of the completed projection.
            # Do not turn invalid geometry into a completed evaluation step.
            raise ValueError("Empty native visualization geometry")
        if len(policy.slam._camera_positions):
            # Native score and uncertainty canvases are 1000 plus a 50-px
            # colorbar. The trajectory implementation caches only a path mask
            # and the number of visited points, independent of input colors.
            canvas = np.zeros((1000, 1050, 3), dtype=np.uint8)
            for _ in range(2):
                policy._traj_vis.draw_trajectory(canvas, policy.slam._camera_positions, policy.slam._last_camera_yaw)
    target = Path(policy.result_path) / "merge_images" / str(policy.task_num)
    target.mkdir(parents=True, exist_ok=True)
    sink.suppressed += 1
    policy.step_num += 1
    return info


def install(mode="sink"):
    """Use 'native', 'sink' or experimental 'compact'. Return reversible process-local handle."""
    if mode not in ("native", "sink", "compact"):
        raise ValueError("Unknown diagnostic output mode")
    if mode == "native":
        return lambda: 0
    modules = {}
    for name, expected in EXPECTED.items():
        module = importlib.import_module(name)
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != expected:
            raise RuntimeError("Unaudited native module: " + name)
        modules[name] = module
    itm = modules["vlfm.policy.itm_policy"]
    base = modules["vlfm.policy.base_objectnav_policy"].BaseObjectNavPolicy
    if isinstance(itm.cv2, CollageSink):
        raise RuntimeError("Collage sink is already installed")
    original_cv = itm.cv2
    target = itm.BaseITMPolicy
    native_info = target._get_policy_info
    sink = CollageSink(original_cv)
    itm.cv2 = sink
    if mode == "compact":
        def readout(self, detections):
            return compact_info(base, self, detections, sink)
        target._get_policy_info = readout

    def restore():
        itm.cv2 = original_cv
        target._get_policy_info = native_info
        return sink.suppressed
    return restore
