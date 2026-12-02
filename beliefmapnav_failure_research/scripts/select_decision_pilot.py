"""Select six failure/success review sets for measurement calibration on the audited baseline."""
import argparse
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path


SEED = 20261202
ANCHOR = "bxsVRursffK:16"
ANCHOR_CONTROL = "bxsVRursffK:84"
STEP = re.compile(rb"^Step: (\d+) \| Mode: ([\w-]+) \| Action: (\d+)\s*$")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def ordering(seed, tag, uid):
    return hashlib.sha256(f"{seed}|{tag}|{uid}".encode()).digest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def context_key(row):
    return row["scene_id"], row["target_category"], row["stdout_path"]


def positive(row):
    return int(row["map_positive_stair_approach_steps"]) > 0


def review(args):
    index = read_csv(args.index)
    observations = read_csv(args.observations)
    by_uid = {r["episode_uid"]:r for r in index}
    by_obs = {r["episode_uid"]:r for r in observations}
    if len(by_uid) != len(index) or len(by_obs) != len(observations) or by_uid.keys() != by_obs.keys():
        raise ValueError("Index and observations must have identical unique Episode IDs")
    previous = {json.loads(line)["episode_uid"] for line in args.previous.read_text().splitlines() if line}
    if not {ANCHOR, ANCHOR_CONTROL} <= previous:
        raise ValueError("Prior matched pilot must include the two anchor episodes")
    for uid, row in by_uid.items():
        obs = by_obs[uid]
        metrics = json.loads(row["metrics_json"])
        if (context_key(row)[2] != obs["stdout_path"] or row["success"] != obs["success"]
                or int(row["action_print_count"]) != int(obs["actions"])):
            raise ValueError(f"Endpoint observation join failed for {uid}")
        row.update({k:obs[k] for k in ["map_positive_stair_approach_steps", "actions", "final_action",
                                        "first_overlap_marker_line", "first_overlap_action_line"]})
        row["post_distance"] = float(metrics["distance_to_goal"])
        # Habitat DistanceToGoalReward on the last transition is previous minus current distance.
        row["pre_distance"] = row["post_distance"] + float(metrics["distance_to_goal_reward"])
        row["start_distance"] = float(row["initial_geodesic_distance"])
        if not all(math.isfinite(row[k]) for k in ("pre_distance", "post_distance", "start_distance")):
            raise ValueError(f"Nonfinite geodesic distance for {uid}")
    if by_uid[ANCHOR]["success"] != "0" or not positive(by_uid[ANCHOR]):
        raise ValueError("Anchor failure signature changed")
    if by_uid[ANCHOR_CONTROL]["success"] != "1" or context_key(by_uid[ANCHOR]) != context_key(by_uid[ANCHOR_CONTROL]):
        raise ValueError("Invalid known paired control")
    used = set()
    selected = []
    issues = []
    chosen_scenes = set()
    flow = []

    def controls(case, require_signal=False):
        return [r for r in index if r["success"] == "1" and r["episode_uid"] not in used | previous
                and context_key(r) == context_key(case) and (not require_signal or positive(r))]

    def select_pair(role, eligible, signal_control=False, anchor=False, diversify=False):
        candidates = [r for r in eligible if r["success"] == "0" and r["episode_uid"] not in used
                      and (anchor or r["episode_uid"] not in previous)]
        pool = candidates
        restriction = ""
        if signal_control:
            exact = [r for r in pool if controls(r, True)]
            if exact:
                pool = exact
                restriction = "exact_context_positive_control_available"
        if diversify:
            fresh = [r for r in pool if r["scene_id"] not in chosen_scenes]
            if fresh:
                pool = fresh
                restriction = "previously_unselected_scene"
        flow.append(dict(slot=role, eligible=len(candidates), after_priority=len(pool), priority=restriction))
        if not pool:
            issues.append(f"No eligible failure for {role}")
            return
        case = min(pool, key=lambda r:ordering(args.seed, role, r["episode_uid"]))
        uid = case["episode_uid"]
        used.add(uid)
        chosen_scenes.add(case["scene_id"])
        relationship = "same_scene_target_attempt"
        options = controls(case, signal_control)
        if anchor:
            control = by_uid[ANCHOR_CONTROL]
            relationship = "prior_anchor_same_scene_target_attempt"
        elif options:
            control = min(options, key=lambda r: (abs(r["start_distance"] - case["start_distance"]),
                                                  ordering(args.seed, uid, r["episode_uid"])))
        elif signal_control:
            pos = [r for r in index if positive(r) and r["success"]=="1" and r["episode_uid"] not in used | previous]
            control = min(pos, key=lambda r:ordering(args.seed, "unpaired_same_signal", r["episode_uid"])) if pos else None
            relationship = "unmatched_positive_reference"
        else:
            control = None
        if control is None:
            relationship = "no_eligible_control"
            issues.append(f"No eligible success for {uid} ({role})")
        selected.append((role, case, control, relationship))
        if control:
            used.add(control["episode_uid"])

    select_pair("known_stair_anchor", [by_uid[ANCHOR]], anchor=True)
    select_pair("new_stair_signal", [r for r in index if positive(r)], signal_control=True)
    near = [r for r in index if r["final_action"] != "0" and r["pre_distance"] < 0.1]
    select_pair("last_forward_leaves_success_radius", [r for r in near if r["final_action"]=="1" and r["post_distance"]>=0.1])
    other = [r for r in near if r["post_distance"] < 0.1]
    turns = [r for r in other if r["final_action"] in ("2","3") and r["success"]=="0"
             and r["episode_uid"] not in used | previous]
    select_pair("last_opportunity_inside", turns if turns else other)
    ordinary = [r for r in index if not positive(r) and
                not (r["final_action"] != "0" and min(r["pre_distance"], r["post_distance"]) < 0.1)]
    for tag in ("unscreened_other_A","unscreened_other_B"):
        select_pair(tag, ordinary, diversify=True)

    # Resolve printed stair action lines to policy step numbers using binary LF line numbers.
    needed = defaultdict(dict)
    for _, case, control, _ in selected:
        for r in [case, control]:
            if r and positive(r):
                needed[r["stdout_path"]][int(r["first_overlap_action_line"])] = r
    for path, goals in needed.items():
        with Path(path).open("rb") as f:
            for n, raw in enumerate(f, 1):
                if n in goals:
                    m = STEP.fullmatch(raw.strip())
                    if not m or m[2] != b"get_close_to_stair":
                        raise ValueError(f"Missing stair step at {path}:{n}")
                    goals.pop(n)["stair_step"] = int(m[1])
                    if not goals:
                        break
        if goals:
            raise ValueError(f"Truncated stdout {path}")
    records = []
    for label, case, control, relationship in selected:
        n = int(case["actions"])
        if label in ("known_stair_anchor", "new_stair_signal"):
            centre = case["stair_step"]
        elif label.startswith("last_"):
            centre = n-1
        else:
            centre = int.from_bytes(ordering(args.seed, "window", case["episode_uid"])[:8],"big") % n
        for side,r in [("failure",case), ("success",control)]:
            if not r:
                continue
            total = int(r["actions"])
            if side == "failure":
                step = centre
            elif label == "new_stair_signal" and positive(r):
                step = r["stair_step"]
            else:
                step = round(centre / max(n-1,1) * (total-1))
            records.append(dict(slot=label, side=side, episode_uid=r["episode_uid"],
                prior_pilot=r["episode_uid"] in previous, scene_id=r["scene_id"], target_category=r["target_category"],
                comparison_uid=(control["episode_uid"] if control else "") if side=="failure" else case["episode_uid"],
                relationship=relationship, start_distance_m=r["start_distance"],
                abs_pair_distance_gap_m=abs(control["start_distance"]-case["start_distance"]) if control else "",
                first_window_step=max(0, step-5), center_step=step, last_window_step=min(total-1,step+5),
                policy_actions=total, positive_map_stair_print=positive(r), final_action=r["final_action"],
                last_pre_env_distance_m=r["pre_distance"], terminal_env_distance_m=r["post_distance"],
                first_overlap_marker_line=r["first_overlap_marker_line"], first_overlap_action_line=r["first_overlap_action_line"],
                stdout_path=r["stdout_path"], stdout_start_line=r["stdout_start_line"], stdout_stats_line=r["stdout_stats_line"],
                original_image_dir=r["image_dir"]))
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out/"pilot.csv").open("x", encoding="utf-8", newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    with (args.out/"design.json").open("x", encoding="utf-8") as f:
        json.dump(dict(seed=args.seed, frames="0-based decision steps; clips include five steps on either side, clipped to episode",
                       population_inference=False, previous_n=len(previous), failures=len(selected),
                       successes=sum(x[2] is not None for x in selected), unmatched_or_unfilled=issues, eligibility=flow,
                       exposed_fields="pilot.csv is an unblinded selection key; reviewers receive RGB clips separately",
                       input_sha256={str(p):sha(p) for p in [args.index,args.observations,args.previous]}), f, indent=2)
    print(json.dumps({"failures":len(selected),"successes":len(records)-len(selected),"issues":issues}))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("index","observations","previous","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--seed",type=int,default=SEED)
    review(p.parse_args())
