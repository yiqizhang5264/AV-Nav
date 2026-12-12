"""Bind natural endpoint distance and STOP to the official instances of each certified pilot pair."""
import argparse
import fcntl
import gzip
import json
import math
from pathlib import Path
import time

import numpy as np
import yaml

from bind_continuation_views import tensor_sha
from memory_pilot_followthrough import lines, read, sha, write_once
from near_view_forks import common
from source_pair import canonical


def terminal_geometry(distances, official, threshold, action, success, frames_ok):
    valid = {k: v for k, v in distances.items() if v is not None and math.isfinite(v)}
    minimum = min(valid.values(), default=None)
    distance_matches = minimum is not None and official is not None and abs(minimum - official) <= .01
    legal = sorted(k for k, v in valid.items() if v < threshold)
    scored_success = bool(action == 0 and legal)
    eligible_matches = official is not None and bool(legal) == (official < threshold)
    bound = bool(frames_ok and distance_matches and eligible_matches and scored_success == success)
    return dict(bound=bound, min_distance_m=minimum, native_distance_m=official,
                per_object_m=distances, within_1cm_of_min=sorted(k for k,v in valid.items() if v-minimum <= .01),
                legal_instances=legal, legal_radius_m=threshold, native_success=success,
                success_from_replay=scored_success, distance_matches=distance_matches, eligibility_matches=eligible_matches,
                uniquely_attributable_success=legal[0] if bound and success and len(legal)==1 else None)


def audit_arm(record_path, args, lib):
    rec = read(record_path)
    source = Path(rec["record"])
    ident = read(source/"identity.json")
    selected = read(source/"selected_live.json")
    prefix = lines(source/"prefix.jsonl")
    if (len(prefix) != rec["action_count"] or [q["t"] for q in prefix] != list(range(len(prefix)))
            or sha(source/"prefix.jsonl") != rec["prefix_sha"] or Path(record_path).resolve() != (source/"record.json").resolve()):
        raise ValueError("Native trajectory or record changed")
    shard = Path(ident["shard"])
    if sha(shard) != ident["shard_sha256"]:
        raise ValueError("Training shard changed")
    with gzip.open(shard, "rt") as f:
        dataset = json.load(f)
    ep = dataset["episodes"][ident["row_index"]]
    group = dataset["goals_by_category"][Path(ep["scene_id"]).name + "_" + ident["category"]]
    all_views = [[str(g["object_id"]), [v["agent_state"]["position"] for v in g["view_points"]]] for g in group]
    if (canonical(ep) != ident["episode_sha256"] or canonical(all_views) != selected["goal_views_sha"]
            or selected["index"] != str(ident["row_index"]) or selected["scene"] != ident["scene"]
            or selected["category"] != ep["object_category"] or selected["start_position"] != ep["start_position"]
            or selected["start_rotation"] != ep["start_rotation"]):
        raise ValueError("Training episode or official goal viewpoints differ")
    groups = {instance: np.asarray(views,dtype=np.float32)
              for instance,views in all_views if views}
    if len(groups) != sum(bool(v) for _,v in all_views):
        raise ValueError("Duplicate official object ID")
    asset, = [s for s in read(args.manifest)["inventory"] if s["scene"] == selected["scene"]]
    cfg = yaml.safe_load((source/"hydra/.hydra/config.yaml").read_text())["habitat"]["task"]
    success_radius = float(cfg["measurements"]["success"]["success_distance"])
    distance_to = str(cfg["measurements"]["distance_to_goal"]["distance_to"]).upper()
    if distance_to != "VIEW_POINTS":
        raise ValueError("Dataset uses a different distance target: "+distance_to)
    tilt = {4: float(cfg["actions"]["look_up"]["tilt_angle"]), 5: -float(cfg["actions"]["look_down"]["tilt_angle"])}
    actual = read(source/"outcome.json")["metrics"]["metrics"]
    last_action = prefix[-1]["action"]
    if len(prefix) < 500 and last_action != 0:
        raise ValueError("Expected natural STOP or full action budget")
    sim = lib.v.build_sim(asset,args.gpu,policy_mesh=True)
    try:
        agent = sim.get_agent(0)
        lib.v.set_start(agent, ep)
        for step in prefix[:-1]:
            if step["action"] == 0:
                raise ValueError("Interior STOP in an uninterrupted natural episode")
            lib.h.actuate(agent,step["action"],tilt)
        raw = sim.get_sensor_observations()
        rgb_hash = tensor_sha(lib.v.rgb_only(raw)[None,...])
        depth_hash = tensor_sha(((raw["depth"].clip(.5,5.)-.5)/4.5)[None,...,None])
        pre = prefix[-1]["pre"]
        pre_position = agent.get_state().position.copy()
        lib.h.actuate(agent,last_action,tilt)
        end = agent.get_state().position.copy()
        if last_action == 0 and not np.array_equal(pre_position,end):
            raise ValueError("STOP moved the agent during replay")
        distances = {k:lib.h.geo.distance_query(lib.v.hs,sim.pathfinder,ends)(end) for k,ends in groups.items()}
        table = lib.v.sem.semantic_table(Path(asset["assets"]["semantic_labels"]["path"]))
        mapped = lib.v.sem.goal_mapping(sim.semantic_scene, table, [g for g in group if g["view_points"]], selected["category"])
        # Official geometry does not depend on simulator annotations; use these IDs
        # only when joining semantic source masks to official goal identities.
        semantic_ids = {str(g["semantic_id"]): str(g["semantic_id"]) for g in mapped["goals"] if not g["reasons"]}
    finally:
        sim.close()
    native_distance = actual.get("distance_to_goal")
    if native_distance is not None and not math.isfinite(native_distance):
        native_distance = None
    geometry = terminal_geometry(distances,native_distance,success_radius,last_action,bool(actual["success"]),
                                 pre["rgb"]==rgb_hash and pre["depth"]==depth_hash)
    return dict(uid=rec["uid"], final_t=len(prefix)-1, action=last_action, stop_called=actual.get("stop_called"),
                end_position=end.tolist(), pre_position=pre_position.tolist(), geometry=geometry,
                semantic_id_to_official=semantic_ids, complete_semantic_inventory=bool(mapped["aligned"]),
                empty_goal_list=[k for k,v in all_views if not v], expected_rgb=pre["rgb"], replay_rgb=rgb_hash,
                expected_depth=pre["depth"], replay_depth=depth_hash, record_sha=sha(record_path),
                prefix_sha=sha(source/"prefix.jsonl"), outcome_sha=sha(source/"outcome.json"))


def source_evidence(followthrough, side):
    output = dict(unique=None, partial_ious={}, reason=None)
    if followthrough is None or followthrough.get("status") != "paired_departure":
        output["reason"] = "no_bound_first_action_departure"
        return output
    replay = followthrough["arms"][side].get("offline_replay")
    if not replay or not replay.get("source_live_box_score_area_equal"):
        output["reason"] = "source_observation_or_mask_unbound"
        return output
    frame = replay["frames"][str(followthrough["latest_source_t"])]
    top = frame.get("top")
    if not frame["rgb_bound"] or not frame["depth_bound"] or not top:
        output["reason"] = "source_not_reproduced"
        return output
    output.update(unique=replay["estimated_latest_source_instance"],
                  partial_ious={k:v for k,v in top["iou"].items() if v>0},
                  reason="source_top_mask_bound",source_t=followthrough["latest_source_t"],
                  complete_legal_inventory=replay["complete_legal_inventory"])
    return output


def join_source(terminal, followthrough):
    if followthrough["uid"] != terminal["uid"]:
        raise ValueError("Followthrough is from another episode")
    results = {}
    for side,end in terminal.get("arms",{}).items():
        if followthrough["arms"][side]["files"]["record.json"] != end["record_sha"]:
            raise ValueError("Followthrough and terminal use different arm records")
        cue = source_evidence(followthrough,side)
        geometry = end["geometry"]
        official = end["semantic_id_to_official"].get(cue["unique"])
        legal = geometry["legal_instances"]
        if not geometry["bound"]:
            relation = "terminal_unbound"
        elif not geometry["native_success"]:
            relation = "no_successful_stop"
        elif official is None:
            relation = "unknown_source_instance"
        elif len(legal) == 1:
            relation = "same_instance" if official in legal else "other_official_instance"
        else:
            relation = "multiple_legal_including_source" if official in legal else "multiple_other_legal_instances"
        results[side] = dict(source=cue, source_official_id=official, successful_stop_relation=relation,
                             source_in_nearest_set=(official in geometry["within_1cm_of_min"]) if official is not None and geometry["bound"] else None)
    return dict(uid=terminal["uid"], arms=results)


def ready_pair(study, offset):
    name = f"{offset:03d}"
    for p in (study/name/"comparison.json",study/"direct_receipt_view"/name/"comparison.json"):
        if p.is_file():
            return p
    return None


def run(args):
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/"worker.lock").open("a") as worker_lock:
        fcntl.flock(worker_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spec=read(args.study/"protocol.json")
        write_once(args.out/"design.json",dict(protocol_sha=sha(args.study/"protocol.json"),manifest_sha=sha(args.manifest),
                  code_sha=sha(Path(__file__)),scope="Post-action terminal geometry. Exact last pre-action RGB and normalized depth, 1cm absolute minimum-distance agreement, official success radius, matching native STOP success. Distances to each goal's official viewpoints. Centimeter-equivalent nearest and multiply eligible objects are retained. Source mask attribution requires separately verified offline followthrough."))
        lib,_,_=common(args)
        terminal_dir=args.out/"terminal"; terminal_dir.mkdir(exist_ok=True)
        joined_dir=args.out/"source_relation"; joined_dir.mkdir(exist_ok=True)
        while True:
            for offset in spec["fit_offsets"]:
                name=f"{offset:03d}.json"
                receipt=ready_pair(args.study,offset)
                if receipt is None:
                    continue
                pair=read(receipt);dest=terminal_dir/name
                if not dest.exists():
                    element=dict(uid=pair["uid"],receipt_sha=sha(receipt),pair_status=pair["status"],arms={})
                    if pair["status"]=="bound":
                        for side in ("control","candidate"):
                            rec=Path(pair[side])
                            if sha(rec)!=pair[side+"_sha"]:
                                raise ValueError("Arm record differs from certified comparison")
                            while True:
                                if args.lock.with_suffix(".priority").exists() or lib.v.free_gpu_mib(args.gpu)<6144:
                                    time.sleep(5)
                                    continue
                                with args.lock.open("a") as lock:
                                    fcntl.flock(lock,fcntl.LOCK_EX)
                                    if args.lock.with_suffix(".priority").exists() or lib.v.free_gpu_mib(args.gpu)<6144:
                                        continue
                                    element["arms"][side]=audit_arm(rec,args,lib)
                                break
                    write_once(dest,element)
                output=joined_dir/name
                follows=next((folder/name for folder in args.followthrough if (folder/name).is_file()),None)
                if follows is not None and not output.exists():
                    element=join_source(read(dest),read(follows))
                    write_once(output,dict(**element,terminal_sha=sha(dest),followthrough_sha=sha(follows)))
            names=[f"{i:03d}.json" for i in spec["fit_offsets"]]
            done=all((terminal_dir/n).is_file() for n in names)
            if done:
                write_once(args.out/"terminal_complete.json",{n:sha(terminal_dir/n) for n in names})
            if done and (not args.followthrough or all((joined_dir/n).is_file() for n in names)):
                write_once(args.out/"complete.json",dict(terminal_rows=len(names),source_rows=len(list(joined_dir.glob("*.json")))))
                return
            if not args.watch:
                return
            time.sleep(10)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("study","out","manifest","library","lock"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--followthrough",type=Path,action="append",default=[])
    parser.add_argument("--gpu",type=int,default=2)
    parser.add_argument("--watch",action="store_true")
    run(parser.parse_args())
