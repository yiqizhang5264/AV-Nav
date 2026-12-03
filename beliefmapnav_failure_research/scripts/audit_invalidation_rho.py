"""Compare the single preceding navigation distance at each first logged count-21 invalidation."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path


def keyed(rows):
    result = {}
    for row in rows:
        uid = row["episode_uid"]
        if uid in result:
            raise ValueError(f"Duplicate episode {uid}")
        result[uid] = row
    return result


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def summary(values):
    values = sorted(values)
    if not values:
        return {"n": 0}

    def percentile(q):
        x = (len(values) - 1) * q
        lo, hi = math.floor(x), math.ceil(x)
        return values[lo] + (x - lo) * (values[hi] - values[lo])

    return dict(n=len(values), min=values[0], q25=percentile(.25),
                median=percentile(.5), q75=percentile(.75), max=values[-1])


def get_case(trigger, item, master):
    t = trigger["step"]
    rows = item["rows"]
    uid = item["episode_uid"]
    if (t <= 0 or [r["policy_step"] for r in rows] != list(range(len(rows))) or
            hashlib.sha256(bytes(r["action"] for r in rows)).hexdigest() != trigger["actions_sha256"] or
            master["stdout_path"] != trigger["stdout_path"] or item["stdout_path"] != trigger["stdout_path"] or
            (master["scene_id"], master["target_category"]) != (trigger["scene"], trigger["goal"])):
        raise ValueError(f"Identity or step mismatch at {uid}")
    first = trigger["all_trigger_events"][0]
    prev, now = rows[t - 1], rows[t]
    invalidations = [e["lf"] for e in now["events"] if e["event"] == "goal_invalidation"]
    counts = [e["lf"] for e in now["events"] if e["event"] == "near_navigation_counter" and e["value"] == 21]
    if (first["t"] != t or first["counter_lf"] not in counts or first["invalidation_lf"] not in invalidations or
            not first["counter_lf"] < first["invalidation_lf"] < now["action_line"] == first["action_lf"] or
            abs(now["distance_m"] - trigger["pre_stop_distance_m"]) > 1e-5):
        raise ValueError(f"Trigger anchor mismatch at {uid}")
    legal = trigger["stop"]["success"]
    if legal != int(trigger["pre_stop_distance_m"] < trigger["radius_m"]):
        raise ValueError(f"Geometry disagreement at {uid}")
    rho = [e for e in prev["events"] if e["event"] == "goal_xy_m"]
    reason = None
    if prev["mode"] != "navigate":
        reason = "preceding_mode_" + prev["mode"]
    elif len(rho) != 1:
        reason = f"preceding_rho_count_{len(rho)}"
    elif not (math.isfinite(rho[0]["value"]) and rho[0]["value"] >= 0 and rho[0]["lf"] < prev["action_line"]):
        raise ValueError(f"Invalid preceding distance at {uid}")
    return dict(episode_uid=uid, scene=trigger["scene"], goal=trigger["goal"], t=t, previous_t=t-1,
                previous_mode=prev["mode"], previous_action=prev["action"], previous_action_lf=prev["action_line"],
                rho_m=None if reason else rho[0]["value"], rho_lf=None if reason else rho[0]["lf"],
                counter_lf=first["counter_lf"], invalidation_lf=first["invalidation_lf"],
                stop_legal=legal, radius_m=trigger["radius_m"], geodesic_at_t_m=trigger["pre_stop_distance_m"],
                original_success=trigger["original"]["success"], exclusion=reason, stdout_path=item["stdout_path"],
                config_sha256=trigger["config_sha256"], policy_sha256=master["policy_sha256"],
                policy_sha256_inferred=master["policy_sha256_inferred"], worker=master["worker"],
                qwen_snapshot=master["qwen_snapshot_recorded"])


def matching_tier(a, b):
    if a["config_sha256"] == b["config_sha256"] and a["policy_sha256"] == b["policy_sha256"] and a["policy_sha256"] not in ("", "unknown"):
        return 0
    if a["policy_sha256"] == b["policy_sha256"] and a["policy_sha256"] not in ("", "unknown"):
        return 1
    return 2


def last_action_control(cases):
    eligible = [c for c in cases if not c["exclusion"]]
    pairs = [(abs(a["rho_m"] - b["rho_m"]), a["episode_uid"], b["episode_uid"])
             for a in eligible if a["stop_legal"] for b in eligible if not b["stop_legal"]
             if matching_tier(a, b) == 0 and (a["scene"], a["goal"], a["previous_action"]) ==
                                             (b["scene"], b["goal"], b["previous_action"])]
    return {"pairs": len(pairs), "closest_gap_legal_illegal": min(pairs) if pairs else None}


def run(triggers, timeline, master):
    with triggers.open(encoding="utf-8") as stream:
        events = keyed(json.load(stream))
    with master.open(encoding="utf-8") as stream:
        index = keyed(csv.DictReader(stream))
    cases = {}
    with gzip.open(timeline, "rt", encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            uid = item["episode_uid"]
            if uid in events:
                if uid in cases:
                    raise ValueError(f"Duplicate timeline: {uid}")
                cases[uid] = get_case(events[uid], item, index[uid])
    if cases.keys() != events.keys():
        raise ValueError("Trigger episode missing from timeline")
    valid = [c for c in cases.values() if c["exclusion"] is None]
    legal = [c for c in valid if c["stop_legal"] == 1]
    illegal = [c for c in valid if c["stop_legal"] == 0]
    groups = {label:summary([c["rho_m"] for c in group]) for label,group in (("legal",legal),("illegal",illegal))}
    overlap = None
    if legal and illegal:
        lo = max(x["min"] for x in groups.values())
        hi = min(x["max"] for x in groups.values())
        if lo <= hi:
            overlap = dict(low_m=lo, high_m=hi, counts={name:sum(lo<=c["rho_m"]<=hi for c in group)
                                        for name,group in (("legal",legal),("illegal",illegal))})
    pairs = [(matching_tier(a,b), abs(a["rho_m"]-b["rho_m"]), a["episode_uid"], b["episode_uid"])
             for a in legal for b in illegal if (a["scene"],a["goal"]) == (b["scene"],b["goal"])]
    pair = None
    if pairs:
        tier, delta, a, b = min(pairs)
        pair = dict(tier=tier, absolute_rho_gap_m=delta, legal=a, illegal=b)
    return dict(cases=[cases[k] for k in sorted(cases)], counts=groups, exclusions=Counter(
                    c["exclusion"] for c in cases.values() if c["exclusion"]), overlap=overlap,
                same_scene_goal_cross_pairs_by_tier=Counter(p[0] for p in pairs), pair=pair,
                hashes={str(p):digest(p) for p in (triggers, timeline, master)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("triggers", "timeline", "master", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = run(args.triggers, args.timeline, args.master)
    args.out.mkdir(exist_ok=False, parents=True)
    with (args.out / "audit.json").open("x",encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    small = {k:v for k,v in result.items() if k not in ("cases","hashes")}
    small["same_previous_action_control"] = last_action_control(result["cases"])
    if result["pair"]:
        ids = {result["pair"][label] for label in ("legal","illegal")}
        small["example"] = [r for r in result["cases"] if r["episode_uid"] in ids]
    print(json.dumps(small, indent=2, allow_nan=False))
