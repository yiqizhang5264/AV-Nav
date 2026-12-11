"""Bind every original accepted-mask landmark to its physical replay and conditional STOP."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

from source_pair import digest, save


def read(path):
    return json.loads(path.read_text())


def physical_point(result, complete_inventory):
    point = result.get("goal")
    if not point:
        return "no_point"
    if not point["on_visible_depth"]:
        return "different_depth"
    if point["visible_legal"]:
        return "verified_legal_surface"
    return "other_surface" if complete_inventory else "unknown_surface"


def consensus(values):
    values = set(values)
    if len(values) == 1:
        return values.pop()
    return "mixed_seeds" if values else "unmeasured"


def classify(row, step):
    label = dict(reason="unbound", mask="unknown", native_point="unknown",
                 bypass_point="unknown", source_instance=None)
    frame = row["frames"].get(str(step))
    if not row["geometry_ok"] or not frame:
        return label
    proposals = frame["proposals"]
    label["reason"] = "no_proposal" if not proposals else "multiple_proposals"
    if len(proposals) != 1:
        return label
    det = proposals[0]
    ious = det["legal"]
    strong = [q["instance"] for q in ious if q["iou"] >= .5]
    if len(strong) == 1:
        label.update(mask="matched", source_instance=strong[0])
    elif ious and row["complete_legal_map"] and det["mask_pixels"]:
        label["mask"] = "zero" if max(q["intersection"] for q in ious) == 0 else "partial"
    trials = det["trials"]
    if trials and [q["seed"] for q in trials] != [0, 1, 2]:
        raise ValueError("Replayed cloud seeds differ")
    label.update(reason=consensus(q["native"]["reason"] for q in trials),
                 score=det["confidence"], bbox=det["xyxy"], mask_sha=det["mask_sha"])
    for field, dest in (("native","native_point"), ("without_near_gate","bypass_point")):
        if frame["pitch"] == 0:
            label[dest] = consensus(physical_point(q[field], row["complete_legal_map"]) for q in trials)
    return label


def summarize(src, conditional, dest):
    dest.mkdir(parents=True, exist_ok=True)
    while not ((src/"complete.json").exists() and (conditional/"completed.json").exists()):
        time.sleep(10)
    plan = read(src/"plan.json")
    expected = len(plan["cases"])
    if (expected != read(conditional/"completed.json")["expected"] or
            read(src/"complete.json")["protocol_sha"] != digest(src/"plan.json") or
            read(conditional/"protocol.json")["source_sha"] != digest(src/"plan.json")):
        raise ValueError("Cohort or protocol mismatch")
    counters = defaultdict(Counter)
    rows = []
    unique = set()
    pairs = defaultdict(set)
    input_hashes = []
    for i, c in enumerate(plan["cases"]):
        uid = c["uid"]
        name = f"{i:03d}_{uid.replace(':', '_')}.json"
        path = src/name
        row, local = read(path), read(conditional/name)
        if row["uid"] != uid or local["uid"] != uid or uid in unique or local["source_sha"] != digest(path):
            raise ValueError("Episode traceability failure: " + uid)
        if any(row[k] != c[k] for k in c) or local["original_success"] != row["source_outcome"]:
            raise ValueError("Historical event differs: " + uid)
        unique.add(uid)
        arm, t = row["arm"], row["t"]
        if arm in pairs[c["pair"]]:
            raise ValueError("Repeated match arm")
        pairs[c["pair"]].add(arm)
        event = row["event"]
        now = classify(row, t)
        future = {str(k):classify(row, k) for k in sorted(map(int, row["frames"])) if k > t}
        uid_scene = uid.rsplit(":", 1)[0]
        bound = row["image_binding"][str(t)]
        axes = {"reason":now["reason"], "mask":now["mask"], "native_point":now["native_point"],
                "binding":bound["binding"], "conditional_status":local["status"]}
        for key, value in axes.items():
            counters[arm+"_"+key][value] += 1
        counters[arm+"_reason_and_mask"][now["reason"]+"/"+now["mask"]] += 1
        counters[arm+"_reason_and_bypass_point"][now["reason"]+"/"+now["bypass_point"]] += 1
        local_outcome = None
        if local["status"] in ("conditional_stop", "conditional_budget"):
            local_outcome = str(c["source_outcome"]) + "->" + str(int(local["success"]))
            counters["conditional_paired"][local_outcome] += 1
            counters["conditional_paired_by_mask"][now["mask"]+"/"+local_outcome] += 1
            counters["conditional_paired_by_surface"][now["bypass_point"]+"/"+local_outcome] += 1
            counters["conditional_paired_by_scene"][uid_scene+"/"+local_outcome] += 1
        item = dict(uid=uid, pair=c["pair"], arm=arm, t=t, scene=uid_scene,
                    source=now, binding=bound["binding"], jpeg=bound["jpeg"], jpeg_sha=bound.get("sha256"),
                    event=event, original_success=c["source_outcome"], original_spl=local["original_spl"],
                    later_observations=future, conditional=local, pair_outcome=local_outcome)
        rows.append(item)
        input_hashes.append([name, local["source_sha"], digest(conditional/name)])
    if expected != len(unique) or any(v != {"empty","nonempty"} for v in pairs.values()):
        raise ValueError("Imbalanced pairing")
    save(dest/"episodes.json", rows)
    save(dest/"inputs.json", input_hashes)
    save(dest/"summary.json", dict(registered=expected, matched_pairs=len(pairs), tables=dict(counters),
         physical_plan_sha=digest(src/"plan.json"), controller_plan_sha=digest(conditional/"protocol.json"),
         rows_sha=digest(dest/"episodes.json"), inputs_sha=digest(dest/"inputs.json"),
         limitations="Historical review acceptance is logged, exact identity is attributed only for a uniquely reproduced proposal. The conditional controller reuses the perceptual point at this step with fresh local memory and no global arbitration. These transitions are not full-policy SR changes."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("replay", "conditional", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    summarize(a.replay, a.conditional, a.out)
