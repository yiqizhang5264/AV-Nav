import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from independent_motion_sample import draw


def episode(scene, idx, success, attempt, distance, category="chair"):
    return dict(episode_uid=f"{scene}:{idx}", scene_id=scene, success=str(success), stdout_path=attempt,
                initial_geodesic_distance=str(distance), target_category=category)


class IndependentSampleTests(unittest.TestCase):
    def test_excludes_entire_prior_scene_and_matches_attempt_category_and_distance(self):
        prior = [episode("prior", 1, 1, "a", 2)]
        index = prior + [episode("prior", 2, 0, "a", 2), episode("new", 0, 0, "a", 6),
                         episode("new", 1, 1, "a", 5), episode("new", 2, 1, "b", 6),
                         episode("new", 3, 1, "a", 6, "sofa"), episode("new", 4, 1, "a", 7.5),
                         episode("unmatched", 0, 0, "a", 0)]
        excluded, flow, pairs = draw(index, prior, 20261203)
        self.assertEqual(excluded, ["prior"])
        self.assertEqual([(r["scene_id"], r["matched"]) for r in flow], [("new", True), ("unmatched", False)])
        self.assertEqual([(f["episode_uid"], s["episode_uid"], g) for f, s, g in pairs], [("new:0", "new:1", 1.)])

    def test_row_order_and_external_endpoint_claims_do_not_affect_pair_draw(self):
        prior = [episode("A", 0, 1, "0", 1)]
        index = prior + [episode("B", i, i % 2, "1", 2) for i in range(8)]
        ids = lambda pairs: [(f["episode_uid"], s["episode_uid"]) for f, s, _ in pairs]
        before = ids(draw(index, prior, 137)[2])
        perturbed = [dict(r, pre_error_m=10000, stairs_agree=False) for r in index[::-1]]
        self.assertEqual(ids(draw(perturbed, prior, 137)[2]), before)


if __name__ == "__main__":
    unittest.main()
