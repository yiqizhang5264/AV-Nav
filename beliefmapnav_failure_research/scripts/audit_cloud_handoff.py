"""Count ordered cloud/invalidation/action prints in original action cycles and matched entry windows."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

from audit_module_events import csv_rows, dump_line
from build_episode_index import checksum
from summarize_module_attribution import read_json_rows


def evidence(row):
    keys = ("map_post_true", "map_post_false", "goal_invalidation")
    seq = [(e["lf"], e["event"]) for e in row["events"] if e["event"] in keys]
    if seq != sorted(seq) or any(lf >= row["action_line"] for lf, _ in seq):
        raise ValueError("Out-of-order pre-action event")
    positive = [lf for lf, k in seq if k == "map_post_true"]
    invalid = [lf for lf, k in seq if k == "goal_invalidation"]
    counts = ["decisions"]
    if positive:
        counts.append("positive")
        if row["mode"] == "navigate":
            counts.append("positive_navigate")
        if row["mode"] == "explore":
            counts.append("positive_explore")
            ordered = bool(invalid and min(positive) < max(invalid))
            counts.append("ordered" if ordered else "positive_explore_no_ordered_print")
            if ordered and max(invalid) > max(lf for lf, k in seq if k.startswith("map_post_")):
                counts.append("ordered_after_final_post")
    return counts, seq


def aggregate(counts):
    steps, uids = Counter(), Counter()
    for c in counts:
        steps.update(c)
        uids.update(c.keys())
    return dict(episodes_or_link_positions=len(counts), steps=steps, presence=uids)


def matched_summary(links, windows):
    result = {}
    for side in ("failure", "success"):
        ids = [r[side+"_uid"] for r in links]
        result[side] = dict(weighted=aggregate([windows[uid] for uid in ids]),
                            unique=aggregate([windows[uid] for uid in sorted(set(ids))]))
    cells = {}
    for flag in ("positive_explore", "ordered", "positive_navigate"):
        c = Counter()
        for r in links:
            a,b = [flag in windows[r[side+"_uid"]] for side in ("failure","success")]
            c[("neither","success_only","failure_only","both")[2*int(a)+int(b)]] += 1
        cells[flag] = c
    return dict(links=len(links), sides=result, paired_presence=cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("events", "pairs", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    timeline, index = args.events/"timeline.jsonl.gz", args.events/"episodes.jsonl"
    episodes = read_json_rows(index)
    links = csv_rows(args.pairs)
    windows, all_counts, examples = {}, {}, {}
    seen = set()
    for r in links:
        for side, outcome in (("failure",0), ("success",1)):
            uid = r[side+"_uid"]
            e = episodes[uid]
            if (e["success"] != outcome or e["first_eligible_step"] is None or e["anchor_mode"] != r[side+"_mode"]
                    or e["scene_id"] != r["scene_id"] or e["target_category"] != r["category"]
                    or e["stdout_path"] != r["stdout_path"] or e["anchor_step"] != e["first_eligible_step"]):
                raise ValueError(f"Matched context mismatch at {uid}")
        if r["failure_uid"] in seen:
            raise ValueError("Repeated matched failure")
        seen.add(r["failure_uid"])
    args.out.mkdir(parents=True, exist_ok=False)
    with gzip.open(timeline, "rt", encoding="utf-8") as f, gzip.open(
            args.out/"positive_cycles.jsonl.gz", "xt", encoding="utf-8") as audit:
        for raw in f:
            t = json.loads(raw)
            uid = t["episode_uid"]
            e, rows = episodes[uid], t["rows"]
            if (uid in all_counts or e["stdout_path"] != t["stdout_path"] or len(rows) != e["action_count"]
                    or [r["policy_step"] for r in rows] != list(range(len(rows)))):
                raise ValueError(f"Invalid action history at {uid}")
            all_counts[uid], windows[uid] = Counter(), Counter()
            anchor = e["first_eligible_step"]
            for row in rows:
                step = row["policy_step"]
                flags, seq = evidence(row)
                all_counts[uid].update(flags)
                if anchor is not None and anchor-5 <= step <= anchor:
                    windows[uid].update(flags)
                if "positive" in flags and row["mode"] in ("explore", "navigate"):
                    ref = dict(uid=uid, success=e["success"], step=step, action=row["action"], mode=row["mode"],
                               action_lf=row["action_line"], stdout=t["stdout_path"], prints=seq, flags=flags[1:])
                    dump_line(audit,ref)
                    for key in ("ordered","positive_explore_no_ordered_print","positive_navigate"):
                        if key in flags:
                            name = str(e["success"])+"_"+key
                            if name not in examples or (uid,step) < (examples[name]["uid"],examples[name]["step"]):
                                examples[name] = ref
    if all_counts.keys() != episodes.keys():
        raise ValueError("Timeline did not cover episode index")
    by_version = defaultdict(lambda: defaultdict(list))
    by_outcome = defaultdict(list)
    for uid,e in episodes.items():
        v = e["policy_sha256"] + "|" + e["policy_sha256_basis"]
        side = "success" if e["success"] else "failure"
        by_outcome[side].append(all_counts[uid])
        by_version[v][side].append(all_counts[uid])
    full = [r for r in links if all(windows[r[s+"_uid"]]["decisions"] == 6 for s in ("failure","success"))]
    report = dict(whole={s:aggregate(c) for s,c in by_outcome.items()},
                  whole_by_policy_hash_and_basis={v:{s:aggregate(c) for s,c in groups.items()} for v,groups in by_version.items()},
                  matched_entry_up_to_six=matched_summary(links,windows), matched_both_full_six=matched_summary(full,windows),
                  examples=examples,
                  units="One decision per final Step print. 'ordered' requires a map_post_true at smaller LF than an "
                        "invalidation in the same final explore cycle. 'ordered_after_final_post' also requires an "
                        "invalidation after the last printed True or False. Neither identifies the physical instance. "
                        "Absent print does not assert absence of a goal change. Matched windows cover t-5 through "
                        "first eligible pre-action step t, clipped at zero. Reused controls count per link in weighted.",
                  sha256={str(p):checksum(p) for p in (timeline,index,args.pairs,Path(__file__))})
    (args.out/"summary.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report["whole"]))


if __name__ == "__main__":
    main()
