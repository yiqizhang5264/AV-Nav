"""Analyze sealed source-view probes; retain every source episode and blocked motion."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


def read_rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def identified(row):
    if not row["detections"]:
        return None
    items = row["detections"][0]["gt"]
    best = max(items, key=lambda x: x["mask_iou"])
    return best["instance"] if best["mask_iou"] >= .5 else None


def successful(branch, instance=None):
    return branch["achieved"] and any(
        proposal["confidence"] >= .80 and any(
            g["mask_iou"] >= .5 and (instance is None or g["instance"] == instance) for g in proposal["gt"])
        for proposal in branch["detections"])


def unit(row, geom):
    prefix = row["prefix"]
    if [v["right_turns"] for v in prefix] != list(range(len(prefix))):
        raise ValueError("Non-contiguous prefix")
    if not row["acquired"] and (len(prefix) != 12 or any(v["target_boxes"] for v in prefix)):
        raise ValueError("Unverified zero trigger")
    rec = {k:row[k] for k in ("scene","row_sha256","category","row_index","acquired")}
    rec.update(dict(source_geo_reachable=geom["reachable"], turns_before_trigger_or_scan_end=len(prefix)-1))
    if not row["acquired"]:
        return rec
    branches = row["branches"]
    if any(p["target_boxes"] for p in prefix[:-1]) or not prefix[-1]["target_boxes"]:
        raise ValueError("Source is not first YOLO target cue")
    srcid = identified(branches["stay"])
    chosen = row["frozen_ranks"]["chosen"]
    options = {**branches, "selected": branches[chosen]}
    for b in options.values():
        if len(b["commands"]) != len(b["motions"]):
            raise ValueError("Missing motion record")
    rec.update(source_instance=srcid, chosen=chosen, source_confidence=prefix[-1]["target_boxes"][0]["confidence"],
               achieved={k:b["achieved"] for k,b in options.items()},
               actions={k:len(b["commands"]) for k,b in options.items()},
               any_legal={k:successful(b) for k,b in options.items()},
               same_legal={k:successful(b,srcid) if srcid is not None else None for k,b in options.items()},
               suffix_rgb={k:b["rgb_sha256"] for k,b in branches.items()})
    return rec


def summarize(records, label):
    triggered = [r for r in records if r["acquired"]]
    evaluated = [r for r in triggered if r["source_instance"] is not None] if label=="same_legal" else triggered
    strategies = dict()
    for k in (next(iter(triggered))["actions"] if triggered else ()):
        strategies[k] = dict(n=len(evaluated), achieved=sum(r["achieved"][k] for r in evaluated),
            hit=sum(r[label][k] for r in evaluated), gains_over_stay=sum(not r[label]["stay"] and r[label][k] for r in evaluated),
            losses_vs_stay=sum(r[label]["stay"] and not r[label][k] for r in evaluated),
            suffix_actions=sum(r["actions"][k] for r in evaluated))
    basic=("stay","left","right","forward","diagonal_left","diagonal_right")
    return dict(episodes=len(records), triggers=len(triggered), verifiable_top_source_instances=sum(
        r["source_instance"] is not None for r in triggered), oracle_gain_over_stay=sum(
        not r[label]["stay"] and any(r[label].values()) for r in evaluated),
        oracle_gain_beyond_original_pool=sum(not any(r[label][k] for k in basic) and any(r[label].values()) for r in evaluated),
        strategies=strategies)


def main(args):
    protocol = json.loads((args.run/"protocol.json").read_bytes())
    completed = json.loads((args.run/"complete.json").read_bytes())
    rows = read_rows(args.run/"outcomes.jsonl")
    geo = json.loads(args.geometry.read_bytes())
    if geo["input_sha256"] != protocol["manifest_sha256"]:
        if not args.expansion_manifest or not args.queue:
            raise ValueError("Expanded source data require their sealed manifest and geometry queue")
        manifest_bytes=args.expansion_manifest.read_bytes()
        expanded=json.loads(manifest_bytes)
        if (hashlib.sha256(manifest_bytes).hexdigest()!=protocol["manifest_sha256"]
                or geo["input_sha256"]!=expanded["origin_manifest_sha256"]
                or hashlib.sha256(args.queue.read_bytes()).hexdigest()!=geo.get("queue_sha256")
                or read_rows(args.queue)!=expanded["pilot"] or expanded["pilot"]!=protocol["samples"]):
            raise ValueError("Unmatched original, expanded or source geometry manifest")
    by_key = {g["row_sha256"]:g for g in geo["checks"]}
    keys = [r["row_sha256"] for r in rows]
    if (len(keys)!=len(set(keys)) or set(keys)!={r["row_sha256"] for r in protocol["samples"]}
            or len(rows)!=completed["n"]):
        raise ValueError("Unmatched or incomplete source episodes")
    results = [unit(r,by_key[r["row_sha256"]]) for r in rows]
    groups=defaultdict(list)
    for row in results:
        groups[row["category"]].append(row)
    acquisition_commit = protocol["commit"] if "commit" in protocol else protocol["code"]
    compact = dict(fold=protocol["folds"],commit=acquisition_commit, distinct_scenes=len({r["scene"] for r in rows}),
        geom_disconnected=[r["row_sha256"] for r in results if not r["source_geo_reachable"]],
        counts_by_category={k:dict(episodes=len(v),triggered=sum(s["acquired"] for s in v)) for k,v in groups.items()},
        choices=Counter(r["chosen"] for r in results if r["acquired"]),
        zero_cue=sum(not r["acquired"] for r in results),prefix_turns=sum(r["turns_before_trigger_or_scan_end"] for r in results),
        unreached_planned_branches=sum(not b["achieved"] for row in rows for b in row["branches"].values()),
        short_forward_actions=sum(s["action"]==1 and abs(s["moved_m"]-.25)>=.02 for row in rows
                                  for b in row["branches"].values() for s in b["motions"]),
        any_legal=summarize(results,"any_legal"),same_source_legal=summarize(results,"same_legal"),
        outcomes_sha256=hashlib.sha256((args.run/"outcomes.jsonl").read_bytes()).hexdigest(),
        geometry_sha256=hashlib.sha256(args.geometry.read_bytes()).hexdigest(),
        endpoint="A branch reaches its prescribed translation and a deployed YOLO target box has score >=0.80 with deployed SAM mask overlapping a legal semantic instance by >=0.50 IoU. No Qwen or STOP. Source matching requires the highest-scored original target mask IoU >=0.50. All episodes including disconnected remain in trigger denominator.")
    if args.repeat_reference:
        compare={r["row_sha256"]:r for r in read_rows(args.repeat_reference/"outcomes.jsonl")}
        both = [r for r in rows if r["row_sha256"] in compare]
        compact["repeat"] = dict(overlap=len(both), exact_episode_rows=sum(r==compare[r["row_sha256"]] for r in both),
                                 different=[r["row_sha256"] for r in both if r!=compare[r["row_sha256"]]])
    with args.output.open("x") as f:
        json.dump(compact,f,indent=2,allow_nan=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("geometry",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--repeat-reference",type=Path)
    p.add_argument("--expansion-manifest",type=Path)
    p.add_argument("--queue",type=Path)
    main(p.parse_args())
