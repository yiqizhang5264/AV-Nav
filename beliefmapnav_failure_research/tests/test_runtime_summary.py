"""Regression checks using synthetic stderr and stdout. No Habitat assets required."""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import runtime_summary as runtime


def stderr(sample=42, token="private-fixture", trailer=True):
    return (
        "environment noise\n"
        "2026-12-01 10:00:00 env config: habitat_baselines:\n"
        "  rl:\n"
        "    policy:\n"
        "      name: HabitatITMPolicyV2\n"
        "      use_vqa: false\n"
        "  eval:\n"
        "    video_option: []\n"
        f"  access_key: {token}\n"
        "habitat:\n"
        f"  seed: {sample}\n"
        "  task:\n"
        "    measurements:\n"
        "      distance_to_goal:\n"
        "        distance_to: VIEW_POINTS\n"
        + ("[2026-12-01 10:00:01] Initializing dataset ObjectNav-v1\n" if trailer else "")
    )


class RuntimeSummaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)

    def test_yaml_includes_both_top_levels_and_requires_boundary(self):
        log = self.work / "stderr.log"
        log.write_text(stderr(), encoding="utf8")
        fields, source = runtime.extract_config(log)
        self.assertIs(fields["habitat_baselines.rl.policy.use_vqa"], False)
        self.assertEqual(fields["habitat.task.measurements.distance_to_goal.distance_to"], "VIEW_POINTS")
        self.assertEqual(source["first_line"], 2)
        self.assertEqual(source["last_line"], 15)
        log.write_text(stderr(trailer=False), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "boundary"):
            runtime.extract_config(log)

    def test_yaml_failure_keeps_values_private(self):
        log = self.work / "stderr.log"
        log.write_text(stderr(token="[private-fixture"), encoding="utf8")
        with self.assertRaises(ValueError) as failure:
            runtime.extract_config(log)
        self.assertNotIn("private-fixture", str(failure.exception))

    def test_lf_binding_includes_initial_events_and_excludes_uncompleted_tail(self):
        log = self.work / "stdout.log"
        marker = runtime.MARKER + b" private-response"
        log.write_bytes(b"boot\nprogress\r" + marker + b"\nStep: 0 | Mode: explore | Action: 1\n"
                        b"episode_stats: {'success': 1.0}\n" + marker + b"\n"
                        b"answer nomal: " + marker + b"\n" + marker + b"\n"
                        b"episode_stats: {'success': 0.0}\n" + marker + b"\n")
        rows = [dict(episode_uid="s:1", stdout_start_line=1, stdout_stats_line=4, success=1),
                dict(episode_uid="s:2", stdout_start_line=6, stdout_stats_line=8, success=0)]
        hits, meta = runtime.scan_stdout(log, rows)
        self.assertEqual(hits, {"s:1": [2], "s:2": [7]})
        self.assertEqual(meta["excluded_marker_lines"], [5, 9])
        rows[1]["success"] = 1
        with self.assertRaisesRegex(ValueError, "outcome disagrees"):
            runtime.scan_stdout(log, rows)
        rows[1]["stdout_start_line"] = 4
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            runtime.scan_stdout(log, rows)

    def test_end_to_end_differences_group_outcomes_and_no_secret_export(self):
        records = []
        for i in range(2):
            attempt = self.work / f"attempt{i}"
            attempt.mkdir()
            (attempt / "stderr.log").write_text(stderr(sample=17+i, token=f"private-fixture-{i}"), encoding="utf8")
            (attempt / "stdout.log").write_bytes(runtime.MARKER + b" private-response\n"
                                                + f"episode_stats: {{'success': {i}.0}}\n".encode())
            records.append(dict(episode_uid=f"s:{i}", scene_id="s", target_category="chair",
                                source_group="main", source_root="/code", suite_av_nav_commit_recorded="abc",
                                policy_sha256="a"*64 if i else "unknown", policy_sha256_inferred="unknown" if i else "b"*64,
                                success=i, metrics_json=json.dumps({"spl": i/2}), failure_reason=("did_not_fail" if i else "false_negative"),
                                stdout_start_line=1, stdout_stats_line=2, stdout_path=str(attempt/"stdout.log")))
        index = self.work / "index.csv"
        with index.open("w", newline="", encoding="utf8") as file:
            writer = csv.DictWriter(file, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        out = self.work / "summary"
        runtime.run(index, out)
        config = json.loads((out / "config_summary.json").read_text(encoding="utf8"))
        self.assertEqual(config["differing_config_keys"], ["habitat.seed", "habitat_baselines.access_key"])
        self.assertIn("inferred-", config["attempts"][0]["version"])
        self.assertIn("recorded-", config["attempts"][1]["version"])
        for file in out.iterdir():
            content = file.read_text(encoding="utf8")
            self.assertNotIn("private-fixture", content)
            self.assertNotIn("private-response", content)
        with (out / "group_statistics.csv").open(encoding="utf8") as stream:
            total = next(csv.DictReader(stream))
        self.assertEqual([total[k] for k in ("episodes", "success", "marked_success", "marked_failed")], ["2","1","1","1"])
        self.assertEqual(float(total["mean_spl"]), 0.25)
        with self.assertRaises(FileExistsError):
            runtime.run(index, out)


if __name__ == "__main__":
    unittest.main()
