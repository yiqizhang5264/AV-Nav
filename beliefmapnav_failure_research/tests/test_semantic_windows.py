"""Protect the historical-frame release gates with tiny synthetic inputs."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import probe_semantic_windows as windows


class SameSizeCV:
    INTER_LINEAR = INTER_AREA = 0

    @staticmethod
    def resize(image, size, interpolation):
        assert image.shape[:2] == size[::-1]
        return image


class SemanticWindowTests(unittest.TestCase):
    def test_identity_uses_dataset_membership_and_checks_runtime(self):
        table = {8: {"category": "tv"}, 9: {"category": "tv"}}
        def obj(i):
            return SimpleNamespace(semantic_id=i, id=f"0_1_{i}", category=SimpleNamespace(name=lambda: "tv"))
        scene = SimpleNamespace(objects=[None, obj(8), obj(9)])
        goals = [{"object_name": "tv_8", "object_id": "8", "object_category": "tv_monitor"}]
        mapping = windows.goal_mapping(scene, table, goals, "tv_monitor")
        self.assertTrue(mapping["aligned"])
        counts = windows.historical_pixels({0: 10, 8: 4, 9: 20}, table, mapping, True, True)
        self.assertEqual(counts["instance_pixels"], {8: 4})
        goal = [{"object_name": "tv_9", "object_id": "8", "object_category": "tv_monitor"}]
        self.assertFalse(windows.goal_mapping(scene, table, goal, "tv_monitor")["aligned"])
        scene.objects.append(obj(8))
        self.assertFalse(windows.goal_mapping(scene, table, goals, "tv_monitor")["aligned"])

    def test_zero_is_distinct_from_unverified(self):
        table = {3: {"category": "chair"}, 8: {"category": "tv"}}
        mapping = {"aligned": True, "goals": [{"semantic_id": 8}]}
        self.assertEqual(windows.historical_pixels({3: 10}, table, mapping, True, True)["target_pixels"], 0)
        self.assertIsNone(windows.historical_pixels({0: 10}, table, mapping, True, True))
        self.assertIsNone(windows.historical_pixels({8: 10}, table, mapping, False, True))
        self.assertIsNone(windows.historical_pixels({8: 10}, table, mapping, True, False))

    def test_competing_duplicate_frames_and_displaced_frames_stay_unreleased(self):
        steps = range(6)
        size = windows.COMPARE_SIZE
        shots = {t: np.full((*size[::-1], 3), v, dtype=np.uint8)
                 for t, v in zip(steps, (0, 0, 30, 60, 90, 120))}
        mask = np.ones(size[::-1], dtype=bool)
        metadata = {"source_panel_size": size, "used_fraction_below_title": 1.0}
        archived = {t: (v, mask, mask, metadata) for t, v in shots.items()}
        archived[5] = (shots[4], mask, mask, metadata)
        result = windows.compare_window(SameSizeCV, steps, archived, shots)
        self.assertEqual([t for t in steps if result[t]["aligned"]], [2, 3])
        self.assertTrue(result[0]["absolute_match_passed"])
        self.assertTrue(result[0]["wrong_step_indistinguishable"])
        self.assertFalse(result[5]["absolute_match_passed"])


if __name__ == "__main__":
    unittest.main()
