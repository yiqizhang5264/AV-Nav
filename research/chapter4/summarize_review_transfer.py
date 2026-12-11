"""Cross-link first affirmative reviews to later cloud writes across the historical census."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import numpy as np
from source_pair import digest, save


GROUPS = {
    "pilot": ("historical_review_reuse01", "review_reuse_cameras01",
              "review_reuse_verification01", "reuse_surface_comparison01"),
    "extension": ("review_reuse_extension01", "review_reuse_extension_cameras01",
                  "review_reuse_extension_verification01", "review_reuse_extension_surface01"),
}


def load(path):
    return json.loads(path.read_text())


def describe(frame, label):
    detection, = frame["detections"]
    physical = next((p for p in detection["dominant"] if p["id"] == label["dominant_id"]), {})
    return dict(role=label["role"], id=label["dominant_id"], raw=physical.get("raw"),
                legal_instance=label["instance"], answer=label["answer"])


def read_group(base, group, names):
    reg, cameras, reviews, surface = [base / n for n in names]
    rows = []
    for i, case in enumerate(load(reg / "physical_registration.json")["rows"]):
        uid = case["uid"]
        name = f"{i:03d}_{uid.replace(':','_')}.json"
        rp = reviews / "reviews" / name
        cp = cameras / name
        obs, cam, association = load(rp), load(cp), load(surface / name)
        if {uid, cam["uid"], obs["uid"], association["uid"]} != {uid}:
            raise ValueError(f"Misbound pair {uid}")
        if digest(cp) != obs["source_sha"] or digest(rp) != association["review_sha"]:
            raise ValueError(f"Upstream file changed for {uid}")
        row = dict(uid=uid, group=group, scene=case["scene"], category=case["category"],
                   version=case["version"], original_success=case["success"], status=obs["status"],
                   gap=case["following"]["gap"], source_post=case["source"]["post"],
                   source_t=case["source"]["t"], write_t=case["following"]["t"],
                   complete_inventory=cam.get("complete_inventory"))
        if obs["status"] == "bound_pair":
            before, after = [describe(cam["branches"][key], obs["labels"][key])
                             for key in ("original_review", "unreviewed_write")]
            needs = not association["exact_request"] and not association["flat"]["same"]
            accept = not needs or after["answer"] == "yes"
            decisions = {k: {"accept": bool(v["accept"]), "calls": v["calls"]}
                         for k, v in obs["methods"].items()}
            decisions["native_surface"] = dict(accept=accept, calls=int(needs))
            row.update(before=before, after=after, relation=obs["dominant_relation"],
                       decisions=decisions, associated=association["flat"]["same"])
        rows.append(row)
    return rows


def summarize(rows):
    bound = [q for q in rows if "decisions" in q]
    counts = defaultdict(Counter)
    strata = defaultdict(Counter)
    paired = defaultdict(dict)
    for q in bound:
        a, b = q["before"], q["after"]
        cells = {"original_success": q["original_success"], "source_post": q["source_post"],
                 "gap": "up_to_6" if q["gap"] <= 6 else "more_than_6",
                 "category": q["category"], "version": q["version"], "scene": q["scene"],
                 "repeat_source_answer": a["answer"]}
        for axis, cell in cells.items():
            stratum = strata[f"{axis}/{cell}"]
            stratum["bound"] += 1
            stratum[f"relation/{q['relation']}"] += 1
            stratum[f"matched_then/{b['role']}"] += int(a["role"] == "matched")
            stratum[f"endpoint/{b['role']}"] += 1
        counts["target_and_dominant_categories"][f"{q['category']} / {a['raw']} / {b['raw']}"] += 1
        counts["relation_and_spatial_association"][f"{q['relation']}/{q['associated']}"] += 1
        counts["endpoint_role_by_origin"][f"{a['role']}/{b['role']}"] += 1
        for k, d in q["decisions"].items():
            s = counts[k]
            s["calls"] += d["calls"]
            s["accepted"] += int(d["accept"])
            s[f"accepted/{b['role']}"] += int(d["accept"])
            s[f"revoked/{b['role']}"] += int(not d["accept"])
            s[f"revoked_and_dominants_differ/{b['role']}"] += int(not d["accept"] and q["relation"] == "different")
    scenes = sorted({q["scene"] for q in rows})
    byscene = {s: [q for q in rows if q["scene"] == s] for s in scenes}
    draws = np.random.default_rng(626).integers(len(scenes), size=(5000, len(scenes)))
    for k in ("requery_all", "requery_if_unsupported", "native_surface"):
        for role in ("matched", "zero"):
            # Paired differences are conditional on binding. Keep the full enrollment separately.
            matrix = np.array([[sum(q.get("after", {}).get("role") == role and
                                    not q["decisions"][k]["accept"] for q in byscene[s]),
                                sum("decisions" in q for q in byscene[s])] for s in scenes])
            sample = matrix[draws].sum(axis=1)
            good = sample[:, 1] > 0
            total = matrix.sum(axis=0)
            paired[k][role] = dict(count=int(total[0]), bound=int(total[1]),
                fraction_bound=float(total[0] / total[1]) if total[1] else None,
                scene_bootstrap95=np.quantile(sample[good, 0] / sample[good, 1], [.025, .975]).tolist() if good.any() else None)
    return dict(registered=len(rows), status=Counter(q["status"] for q in rows), bound=len(bound),
                scenes=len(scenes), counts=counts, strata=strata, paired_revocations=paired)


def run(base, out):
    out.mkdir(parents=True, exist_ok=False)
    registrations = {k: digest(base / src[0] / "physical_registration.json") for k, src in GROUPS.items()}
    save(out / "design.json", dict(code=digest(Path(__file__)), registrations=registrations,
         scope="Primary unit is one historical first affirmative and its first subsequent cloud without a new logged review. Pilot 40, extension 304, together all eligible sequences. Bound requires the original native unique high YOLO detection recovered in each frame. A named dominant ID covers >=80% of the mask. A different named ID proves different surfaces, not necessarily a different category or invalid goal. No-match and incomplete goal mappings are separate. Historical source query answered yes by enrollment. Alternative actions are at the write boundary, without a trajectory suffix.",
         analysis="Compare all accepted, actual recheck of all later masks, metric reprojection and exact native bidirectional 3D association assuming same floor. Keep unbound pairs, original success strata, time gap, policy version and initial map marker. 5000 whole-scene bootstrap draws for avoided zero and lost matched writes among bound pairs."))
    all_rows = []
    for k, paths in GROUPS.items():
        while not (base / paths[3] / "summary.json").exists():
            time.sleep(8)
        group = read_group(base, k, paths)
        save(out / f"{k}.json", summarize(group))
        all_rows.extend(group)
    if len(all_rows) != 344 or len({q["uid"] for q in all_rows}) != 344:
        raise ValueError("Unexpected enrollment")
    save(out / "rows.json", all_rows)
    save(out / "summary.json", summarize(all_rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.base, args.out)
