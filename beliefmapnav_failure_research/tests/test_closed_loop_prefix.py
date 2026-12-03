import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import closed_loop_prefix as prefix


class Table:
    def __init__(self, order):
        self.rows = np.asarray(order, dtype=int)
        self.keys = np.array([[2, 0, 1], [-1, 2, 5]])
        self.values = np.array([[0.4], [0.8]], dtype=np.float32)

    def key_tensor(self):
        return self.keys

    def active_buf_indices(self):
        return self.rows

    def value_tensors(self):
        return [self.values]


def policy():
    floor = NS(frontiers=np.array([[1., 2.]]))
    table = Table([0, 1])
    world = NS(hashmap=lambda: table, attribute=lambda name: np.ones((2, 1, 3 if name == "color" else 1)))
    point = NS(world=world, conf_hash_map=table, hash_scale_score=table, emb_keys=np.ones((2, 1)),
               embedding_book=np.ones((2, 3)), count=np.ones(2))
    planner = NS(infer=lambda waypoints: waypoints[::-1])
    return NS(_num_steps=0, mode="explore", _object_map=NS(clouds={}, last_target_coord=None),
              _observations_cache={}, _obstacle_map=floor, _obstacle_map_list=[floor], _value_map=NS(),
              _acyclic_enforcer=NS(history=set()), slam=NS(point_state=point), path_planner=planner,
              _pointnav_policy=NS(pointnav_test_recurrent_hidden_states=np.zeros(2),
                                  pointnav_prev_actions=np.zeros(1)))


def write(path, *, trigger=True, changed=None):
    state = policy()
    cp = NS(random=NS(random=lambda n: np.arange(n)))
    old_random = cp.random.random
    old_infer = state.path_planner.infer
    with patch.dict(sys.modules, {"cupy":cp}):
        rec = prefix.PrefixRecorder(path, "scene:1")
        for t in range(2):
            state._num_steps = t
            rgb = np.ones((2, 2), dtype=np.uint8)
            if changed == "input" and t == 0:
                rgb[0, 0] = 0
            rec.begin(state, dict(observations={"rgb": rgb}, masks=None, prev_actions=None, rnn_hidden_states=None))
            rec.event("pointnav", state, dict(goal=np.ones(2), stop=False))
            cp.random.random(4)
            state.path_planner.infer([2, 1])
            if t == 1 and trigger:
                if changed == "hidden":
                    state._pointnav_policy.pointnav_test_recurrent_hidden_states[0] = 1
                rec.before_gate(state, dict(goal=np.ones(2),g=np.ones(2),r=np.zeros(2),invalid_xy=[[0, 1]]),
                                {"t":t})
            rec.finish(state, dict(goal=None,action_numpy=3 if changed == "branch_action" and t == 1 else 2))
        rec.close()
    assert old_random is cp.random.random
    assert old_infer is state.path_planner.infer


class PrefixTests(unittest.TestCase):
    def test_hash_avoids_allocator_order_and_preserves_dtype(self):
        self.assertEqual(prefix._logical_table(Table([0, 1])), prefix._logical_table(Table([1, 0])))
        self.assertNotEqual(prefix.value_digest(np.zeros(1,dtype="f4")), prefix.value_digest(np.zeros(1,dtype="f8")))
        self.assertNotEqual(prefix.value_digest([1, 2]), prefix.value_digest([2, 1]))

    def test_branch_stops_before_action_and_tracks_solver(self):
        with tempfile.TemporaryDirectory() as tmp:
            a,b = Path(tmp)/"a", Path(tmp)/"b"
            write(a)
            write(b,changed="branch_action")
            r = prefix.compare_files(a,b)
            self.assertEqual((r["status"],r["branch_t"],r["matched_decisions"]),("matched_branch_prefix",1,1))
            branch = [json.loads(s) for s in a.read_text().splitlines()][-2]["groups"]
            self.assertIn("cupy_draws",branch)
            self.assertIn("route_solver_calls",branch)
            self.assertNotIn("action",branch)

    def test_input_and_boundary_differences(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp)/"a"
            write(a)
            for change,phase,group in [("input","begin","input/observations"),("hidden","branch","pointnav/hidden")]:
                b = Path(tmp)/change
                write(b,changed=change)
                out = prefix.compare_files(a,b)
                self.assertEqual(out["status"],"prefix_diverged")
                self.assertEqual(out["first_difference"]["phase"],phase)
                self.assertIn(group,out["first_difference"]["groups"])

    def test_no_trigger_partial_and_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            a,b = Path(tmp)/"a", Path(tmp)/"b"
            write(a,trigger=False)
            write(b,trigger=False)
            self.assertEqual(prefix.compare_files(a,b)["status"],"matched_no_trigger")
            rows = [json.loads(s) for s in a.read_text().splitlines()]
            rows[-1]["gaps"] = ["unknown_field/TypeError"]
            b.write_text("\n".join(json.dumps(s) for s in rows))
            self.assertEqual(prefix.compare_files(a,b)["status"],"incomplete_capture")
            b.write_text("\n".join(json.dumps(s) for s in rows[:-1]))
            self.assertEqual(prefix.compare_files(a,b)["status"],"partial_or_missing_footer")


if __name__ == "__main__":
    unittest.main()
