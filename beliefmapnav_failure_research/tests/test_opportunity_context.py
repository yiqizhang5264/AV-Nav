import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from summarize_opportunity_context import BANDS, summarize


def row(uid, minimum, post, outcome=0, mode="explore", action=1):
    # First and third decisions inside on the two-visit fixture; count the first only.
    distances = [minimum, max(minimum, .2), minimum, post]
    intervals = [[0, 0], [2, 2]] if minimum < .1 else []
    boundaries = [dict(first_mode=mode, first_action=action, first_stdout_lf=2),
                  dict(first_mode="navigate", first_action=0, first_stdout_lf=4)] if intervals else []
    base = dict(episode_uid=uid, scene_id="s", target_category="chair", stdout_path="stdout")
    master = dict(base, success=str(outcome), action_print_count="3", stdout_start_line="1", stdout_stats_line="5",
                  dataset_row_sha256=uid + "-data")
    replay = dict(base, success=outcome, action_count=3, stdout_start_line=1, stdout_stats_line=5,
                  episode_row_sha256=uid + "-data", status="aligned", radius_m=.1, config_sha256="cfg",
                  cached_distance_trace_m=distances, opportunities=dict(intervals=intervals, boundaries=boundaries,
                      first_step=0 if intervals else None, min_pre_m=minimum, min_pre_step=0))
    return master, replay


class OpportunityContextTests(unittest.TestCase):
    def test_strict_bands_and_only_first_visit_include_unknown_denominator(self):
        x, y = {}, {}
        for uid, d in enumerate([.09, .1, .5, 1., 3.]):
            x[str(uid)], y[str(uid)] = row(str(uid), d, 0.)
        x["s"], y["s"] = row("s", .01, .01, 1, "navigate", 3)
        x["u"], y["u"] = row("u", 0., 0.)
        y["u"].update(status="unknown_distance", opportunities=None)
        groups = summarize(x, y)["by_original_success"]
        self.assertEqual(groups["0"]["distance_bands"], dict.fromkeys(BANDS, 1))
        self.assertEqual(groups["0"]["total"], 6)
        self.assertEqual(groups["0"]["aligned"], 5)
        self.assertEqual(groups["0"]["unknown"], 1)
        self.assertEqual(groups["0"]["first_mode_action"], {"explore":{"1":1}})
        self.assertEqual(groups["1"]["first_mode_action"], {"navigate":{"3":1}})

    def test_rejects_stale_first_interval_and_different_row_hash(self):
        master, episode = row("s", .09, .09)
        episode["opportunities"]["intervals"] = [[2, 2]]
        with self.assertRaisesRegex(ValueError, "intervals"):
            summarize({"s":master}, {"s":episode})
        episode["episode_row_sha256"] = "stale"
        with self.assertRaisesRegex(ValueError, "hash"):
            summarize({"s":master}, {"s":episode})


if __name__ == "__main__":
    unittest.main()
