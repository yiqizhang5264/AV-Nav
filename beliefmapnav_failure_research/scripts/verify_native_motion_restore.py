"""Restore the native, renderer-free motion subsystem at a recorded pre-action gate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

import probe_action_geometry as geo
from build_episode_index import checksum
from probe_aa_source_instances import policy_pose
from replay_full_opportunities import EngineCache, check_start, run_config
from report_closed_loop_gate import historical, read_json
from screen_endpoints import STEP


def require(value, message):
    if not value:
        raise ValueError(message)


def frame(agent):
    state = agent.get_state()
    q = state.rotation
    pos = np.asarray(state.position, dtype=np.float32).copy()
    rot = np.array([q.x, q.y, q.z, q.w], dtype=np.float64)
    return pos, rot


class Distances:
    def __init__(self, hs, engine, views):
        self.engine = engine
        self.path = hs.MultiGoalShortestPath()
        self.path.requested_ends = views
        self.last_query = None
        self.value = None

    def get(self, pos):
        if self.last_query is None or not np.allclose(pos, self.last_query, atol=1e-4):
            self.path.requested_start = pos
            self.engine.pathfinder.find_path(self.path)
            self.value = float(self.path.geodesic_distance)
            require(np.isfinite(self.value), "Non-finite reference geodesic")
            self.last_query = pos.copy()
        return self.value


def trace(engine, distances, actions):
    agent = engine.get_agent(0)
    positions, rotations, values, collisions = [], [], [], []
    for i in range(len(actions)+1):
        if i:
            action = actions[i-1]
            # In the calibrated sensorless scene only forward/turn commands
            # affect the base transform. Pitch and STOP leave it unchanged.
            collisions.append(bool(agent.act(action)) if action in (1,2,3) else False)
        p, q = frame(agent)
        positions.append(p)
        rotations.append(q)
        values.append(distances.get(p))
    return tuple(map(np.asarray, (positions, rotations, values, collisions)))


def compare(reference, restored):
    p1, q1, d1, c1 = reference
    p2, q2, d2, c2 = restored
    qdiff = np.minimum(np.linalg.norm(q1-q2,axis=1), np.linalg.norm(q1+q2,axis=1))
    values = dict(position_error_m=np.linalg.norm(p1-p2,axis=1),
                  quat_sign_invariant_l2=qdiff, geodesic_error_m=np.abs(d1-d2))
    channels = {}
    for name,x,y in zip(("position","quaternion_xyzw","geodesic","collision"),reference,restored):
        b1 = x.reshape(len(x),-1).view(np.uint8)
        b2 = y.reshape(len(y),-1).view(np.uint8)
        different = np.flatnonzero(np.any(b1 != b2, axis=1))
        channels[name] = dict(total=len(x), exact_rows=int(len(x)-len(different)),
                              first_different_offset=int(different[0]) if len(different) else None,
                              reference_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                              restored_sha256=hashlib.sha256(y.tobytes()).hexdigest())
    return dict(channels=channels,max_errors={k:float(v.max()) for k,v in values.items()},
                all_bitwise_equal=all(v["exact_rows"]==v["total"] for v in channels.values()))


def audit(root, arm, out):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    uid = read_json(arm/"selected.json")["uid"]
    master, native = historical(root,{uid})
    row, ref = master[uid], native[uid]
    sel = read_json(arm/"selected.json")
    meta = read_json(root/"diagnostics/full_opportunities_01/run.json")
    origin = Path(meta["habitat_sim_path"]).resolve()
    require(Path(sel["package_origins"]["habitat_sim"]).resolve() == origin,"Simulator package changed")
    sys.path.insert(0, str(origin.parent.parent))
    import habitat_sim as hs
    import magnum as mn
    require(hs.__version__.split("+")[0]=="0.2.5" and Path(hs.__file__).resolve()==origin,"Wrong simulation kernel")
    gate = [json.loads(l) for l in (arm/"gate.jsonl").read_text().splitlines()]
    first, = [r for r in gate if r.get("first_eligible")]
    onset = first["t"]
    rich = [json.loads(l) for l in (arm/"observer.jsonl").read_text().splitlines()]
    obs = rich[1:]
    actions = [r["action"] for r in obs]
    valid = read_json(arm/"validated.json")
    require(gate[0]["uid"]==rich[0]["uid"]==valid["uid"]==uid and gate[0]["arm"]=="control"
            and gate[-1]["completed"] and valid["stdout_sha256"]==checksum(arm/"stdout.log")
            and valid["steps"]==len(actions),"Invalid control arm")
    decisions = []
    with (arm/"stdout.log").open("rb") as f:
        for line in f:
            m = STEP.fullmatch(line.strip())
            if m:
                decisions.append((int(m[1]), m[2].decode(),int(m[3])))
    require(decisions==[(t,r["mode"], r["action"]) for t,r in enumerate(obs)],"Source actions or modes disagree")
    psha = read_json(arm/"launch.json")["policy_sha256"]
    require(psha==row["policy_sha256"] and 0 < onset < len(actions) and not first["release"],"Missing unmodified branch")
    run, flat, block = run_config(Path(row["provenance_path"]).with_name("stderr.log"))
    ep, mesh, key, goals, dataset_sha = geo.episode_geometry(row,run)
    require(sel["episode_sha256"]==row["dataset_row_sha256"] and sel["dataset_sha256"]==dataset_sha==ref["dataset_sha256"]
            and sel["config_block_sha256"]==block["extracted_block_sha256"]==ref["config_sha256"]
            and sel["start_position"]==ep["start_position"] and sel["start_rotation"]==ep["start_rotation"]
            and sel["goals_key"]==key, "Episode/configuration mismatch")
    views = np.concatenate([v for _,_,v in goals]).astype(np.float32)
    def engine(cache):
        return cache.get(row,ep,mesh,run,flat,ref["config_sha256"])
    record = {}
    base = EngineCache(hs)
    try:
        sim = engine(base)
        require(max(check_start(sim,ep))<1e-5, "Unaligned start")
        distances = Distances(hs,sim,views)
        trace(sim,distances,actions[:onset])
        agent = sim.get_agent(0)
        p,q = frame(agent)
        matrix = np.array(agent.body.object.transformation, dtype=np.float32)
        state_file = out/"motion.npz"
        with state_file.open("xb") as f:
            np.savez(f,position=p,rotation_xyzw=q,body_matrix=matrix,last_query=distances.last_query,
                     last_distance=np.array(distances.value),viewpoints=views)
        reference = trace(sim,distances,actions[onset:])
    finally:
        base.close()
    p,q,d,c = reference
    residual = max(np.linalg.norm(policy_pose(ep,point)[:2]-ob["xy"]) for point,ob in zip(p[:-1],obs[onset:]))
    require(residual<1e-4 and abs(d[-1]-ref["replay_post_m"])<1e-4,"Uninterrupted continuation does not match the original case")
    # Restore two fresh engines for each representation; compare them also to
    # the uninterrupted engine to detect systematic roundtrip errors.
    for method in ("agent_state","body_matrix"):
        replicas = []
        for _ in range(2):
            cache = EngineCache(hs)
            try:
                sim = engine(cache)
                agent=sim.get_agent(0)
                with np.load(state_file,allow_pickle=False) as s:
                    if method=="agent_state":
                        st=agent.get_state()
                        st.position=s["position"]; st.rotation=s["rotation_xyzw"]; st.sensor_states={}
                        agent.set_state(st)
                    else:
                        agent.body.object.transformation=mn.Matrix4(s["body_matrix"])
                    dist=Distances(hs,sim,s["viewpoints"])
                    dist.get(s["last_query"])
                    require(abs(dist.value-float(s["last_distance"]))<1e-4,"Query cache reinitialization changed branch distance")
                    replicas.append(trace(sim,dist,actions[onset:]))
            finally:
                cache.close()
        record[method] = dict(uninterrupted_vs_restore=[compare(reference,s) for s in replicas],
                              restore_vs_restore=compare(*replicas))
    return dict(uid=uid,arm=gate[0]["arm"],branch_step=onset,actions_after_branch=len(actions)-onset,
                reference_source="native sensorless replay of issued actions",historical_config_sha256=ref["config_sha256"],
                episode_sha256=sel["episode_sha256"],dataset_sha256=dataset_sha,navigation_mesh=str(mesh),
                habitat_sim_path=str(origin),habitat_sim_version=hs.__version__,source_sha256=checksum(Path(__file__)),
                actions_after_sha256=hashlib.sha256(bytes(actions[onset:])).hexdigest(),observer_sha256=checksum(arm/"observer.jsonl"),
                gate_sha256=checksum(arm/"gate.jsonl"),checkpoint_sha256=checksum(state_file),
                checkpoint_bytes=state_file.stat().st_size,initial_orientation_xyzw=reference[1][0].tolist(),
                branch_native_position=reference[0][0].tolist(),reference_max_recorded_xy_error_m=float(residual),
                branch_distance_m=float(d[0]),endpoint_distance_m=float(d[-1]),measured_collisions=int(c.sum()),
                methods=record,scope="CPU navmesh motion conditioned on recorded actions; renderer, RGB-D, sensor pitch, task state, random generators, policy, planners, and services are outside this comparison.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","control_arm","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=False)
    result=audit(a.root,a.control_arm,a.out)
    with (a.out/"motion.json").open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    print({k:[z["all_bitwise_equal"] for z in v["uninterrupted_vs_restore"]] for k,v in result["methods"].items()})

