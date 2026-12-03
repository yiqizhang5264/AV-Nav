"""Check episode identity, action indexing and endpoint validation on synthetic CPU geometry."""

import gzip
import hashlib
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import probe_action_geometry as geometry
import probe_habitat_motion as motion


class FlatFinder:
    def load_nav_mesh(self, path):
        return Path(path).is_file()

    def try_step_no_sliding(self, source, dest):
        return dest

    def try_step(self, source, dest):
        raise AssertionError("Expected no-sliding filter from run config")

    def find_path(self, request):
        request.geodesic_distance = np.linalg.norm(request.requested_ends - request.requested_start, axis=1).min()
        return True


class GeometryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)
        self.hs = SimpleNamespace(MultiGoalShortestPath=SimpleNamespace)
        self.episode = dict(start_position=[0, 1, 0], start_rotation=[0, 0, 0, 1], object_category="tv_monitor",
                            scene_id="data/scene_datasets/hm3d/S/S.basis.glb")
        goal = lambda point: dict(view_points=[dict(agent_state=dict(position=point))])
        payload = dict(episodes=[self.episode], goals_by_category={
            "S.basis.glb_tv_monitor": [goal([0, 1, -0.25]), goal([10, 2, 0])],
            "S.basis.glb_tv": [goal([99, 99, 99])],
        })
        dataset = self.work / "content.json.gz"
        with gzip.open(dataset, "wt", encoding="utf-8") as stream:
            json.dump(payload, stream)
        mesh = self.work / "scenes/hm3d/S/S.basis.navmesh"
        mesh.parent.mkdir(parents=True)
        mesh.touch()
        self.stderr = self.work / "stderr.log"
        self.stderr.write_text(
            "env config: habitat_baselines:\n  seed: 0\nhabitat:\n  dataset:\n    scenes_dir: scenes\n"
            "  task:\n    measurements:\n      distance_to_goal:\n        distance_to: VIEW_POINTS\n"
            "  simulator:\n    forward_step_size: 0.25\n    turn_angle: 30\n    habitat_sim_v0:\n"
            "      allow_sliding: false\nInitializing dataset ObjectNav-v1\n", encoding="utf-8")
        stdout = self.work / "stdout.log"
        stdout.write_text("junk\nStep: 0 | Mode: explore | Action: 1\nStep: 1 | Mode: explore | Action: 2\n"
                          "Step: 2 | Mode: explore | Action: 4\nStep: 3 | Mode: done | Action: 0\n"
                          "episode_stats: {}\nStep: 0 | Mode: other | Action: 1\n", encoding="utf-8")
        self.row = dict(episode_uid="S:0", episode_id="0", scene_id="S", stdout_path=str(stdout), stdout_start_line="2",
                        stdout_stats_line="6", source_root=str(self.work), dataset_file=str(dataset),
                        dataset_scene_path=self.episode["scene_id"], target_category="tv_monitor", initial_geodesic_distance="9",
                        provenance_path=str(self.work / "provenance.txt"), action_print_count="4",
                        dataset_row_sha256=hashlib.sha256(geometry.jdump(self.episode).encode()).hexdigest(),
                        metrics_json=json.dumps(dict(distance_to_goal=0, distance_to_goal_reward=0, traveled_stairs=0)))
        self.pilot = dict(self.row, last_pre_env_distance_m="0", terminal_env_distance_m="0",
                          policy_actions="4", final_action="0", center_step="0")

    def test_archive_endpoint_and_viewpoint_identity(self):
        # Make an import-like native module with a hashable cache key.
        class FakeModule:
            PathFinder = FlatFinder
            MultiGoalShortestPath = SimpleNamespace

        result = geometry.reconstruct(FakeModule, self.row, self.pilot, 0.01)
        self.assertEqual(result["alignment"], "endpoint_checks_passed")
        self.assertEqual(result["goals_key"], "S.basis.glb_tv_monitor")
        self.assertEqual(result["total_viewpoints"], 2)
        self.assertEqual(result["geometry_estimate_pre_action_steps_within_1m"], [0, 1, 2, 3])
        self.assertEqual(result["center_estimated_distance_m"], 0.25)
        self.assertEqual(result["start_info_distance_m"], 9)
        self.row["metrics_json"] = json.dumps(dict(distance_to_goal=2, distance_to_goal_reward=0, traveled_stairs=0))
        self.pilot.update(last_pre_env_distance_m="2", terminal_env_distance_m="2")
        result = geometry.reconstruct(FakeModule, self.row, self.pilot, 0.01)
        self.assertEqual(result["alignment"], "unaligned")
        self.assertEqual(result["post_error_m"], -2)

    def test_nonidentity_heading_turn_and_tilt(self):
        a = math.radians(90) / 2
        ep = dict(self.episode, start_rotation=[0, math.sin(a), 0, math.cos(a)])
        run = geometry.settings(self.stderr)
        pos = geometry.positions(FlatFinder(), run, ep, [1, 2, 1, 5, 3, 1])
        np.testing.assert_allclose(pos[1], [-.25, 1, 0], atol=1e-7)
        np.testing.assert_allclose(pos[3], [-.25 - .25 * math.cos(math.pi / 6), 1, .125], atol=1e-7)
        np.testing.assert_array_equal(pos[3], pos[5])
        np.testing.assert_allclose(pos[6] - pos[5], [-.25, 0, 0], atol=1e-7)

    def test_native_controls_keep_stop_and_camera_out_of_body_actions(self):
        calls = []
        state = SimpleNamespace(position=np.zeros(3), rotation=None, sensor_states={})

        def set_state(initial, reset_sensors):
            self.assertTrue(reset_sensors)
            self.assertEqual(initial.rotation, self.episode["start_rotation"])
            state.position = np.array(initial.position, dtype=np.float32)

        def act(action):
            calls.append(action)
            if action == 1:
                state.position[2] -= .25

        agent = SimpleNamespace(get_state=lambda: state, set_state=set_state, act=act)
        engine = SimpleNamespace(get_agent=lambda i: agent)
        result = motion.run_motion(engine, self.episode, [2, 1, 4, 3, 5, 0])
        self.assertEqual(calls, [2, 1, 3])
        self.assertEqual(len(result), 7)
        np.testing.assert_array_equal(result[0], [0, 1, 0])
        np.testing.assert_array_equal(result[-1], [0, 1, -.25])


if __name__ == "__main__":
    unittest.main()
