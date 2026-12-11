"""Learn the incremental verified task value of a camera move using fit scenes only."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

if __package__:
    from .paired_value import N_BOOT, PRIORS, PRIMITIVE_COST, predictors, prepared, read_run
    from .source_pair import digest, save
else:
    from paired_value import N_BOOT, PRIORS, PRIMITIVE_COST, predictors, prepared, read_run
    from source_pair import digest, save


MODES = ("verified_only", "verified_and_source_verdict")


def design(prefix, projection, geometry, verdict, mode):
    reference, features = prepared(prefix, projection, geometry)
    # Weak source detections would not have been sent by the strong-box gate.
    strong = prefix[-1]["target_boxes"][0]["confidence"] >= .8
    if strong != (verdict is not None):
        raise ValueError("Source review missing or retrospectively forced")
    if mode == "verified_and_source_verdict":
        # Retain the pooled action-family estimate as the sparse-data prior.
        state = verdict or "unreviewed"
        features = {a: ([keys[0], f"{keys[1]}/{state}", f"{keys[2]}/{state}"], cost)
                    for a, (keys, cost) in features.items()}
    elif mode != "verified_only":
        raise ValueError(mode)
    return reference, features


def fit_table(data, verified, exclude=None):
    acc = defaultdict(lambda: defaultdict(lambda: [0., 0]))
    scenes = set()
    for uid, item in data.items():
        scene = item["scene"]
        if scene == exclude:
            continue
        scenes.add(scene)
        if not item["acquired"]:
            continue
        labels = verified[uid]["labels"]
        ref = labels[item["reference"]]["raw_value"]
        within = defaultdict(list)
        for action, (keys, _) in item["features"].items():
            for key in keys:
                within[key].append(labels[action]["raw_value"] - ref)
        for key, differences in within.items():
            acc[key][scene][0] += float(np.mean(differences))
            acc[key][scene][1] += 1
    return sorted(scenes), {k: dict(v) for k, v in acc.items()}


def select(item, table):
    base, features = item["reference"], item["features"]
    scores = {base: 0.}
    for action, (keys, cost) in features.items():
        if action == base:
            continue
        estimates = np.zeros(1 + N_BOOT)
        for key, prior in zip(keys, PRIORS):
            total, count = table.get(key, (0., 0.))
            estimates = (total + prior * estimates) / (count + prior)
        cost_delta = cost - features[base][1]
        scores[action] = float(np.quantile(estimates[1:], .1)) - PRIMITIVE_COST * cost_delta
    return max(scores, key=lambda k: (scores[k], k == base, -features[k][1], k)), scores


def features_only(rows, geometry, verdicts, mode):
    data = {}
    for r in rows:
        uid = r["row_sha256"]
        item = {k: r[k] for k in ("row_sha256", "row_index", "category", "scene", "acquired")}
        if r["acquired"]:
            base, features = design(r["prefix"], r["frozen_ranks"]["scores"],
                                    geometry[uid], verdicts.get(uid), mode)
            item.update(reference=base, features=features, source_verdict=verdicts.get(uid))
        data[uid] = item
    return data


def make_record(item, table):
    rec = {k: v for k, v in item.items() if k != "features"}
    if item["acquired"]:
        rec["selected"], rec["prospective_scores"] = select(item, table)
    return rec


def fit(source, geometry, endpoints, model, crossfit):
    from value_report import report
    rows, geo, implementation = read_run(source, geometry)
    verification = json.loads(endpoints.read_text())
    if digest(source/"outcomes.jsonl") != verification["source_sha"]:
        raise ValueError("Wrong verifier endpoint archive")
    protocol = json.loads((source/"protocol.json").read_text())
    if {x["fold"] for x in protocol["samples"]} != {"fit"}:
        raise ValueError("Non-training calibration data")
    verified = {x["row_sha256"]: x for x in verification["records"]}
    if set(verified) != set(geo):
        raise ValueError("Incomplete verified training endpoints")
    verdicts = {uid: r["labels"]["stay"]["measured_review"] for uid, r in verified.items()
                if r["acquired"]}
    variants = {}
    summaries = {}
    for mode in MODES:
        data = features_only(rows, geo, verdicts, mode)
        scenes, table = fit_table(data, verified)
        variants[mode] = table
        records = []
        for scene in scenes:
            train_scenes, train = fit_table(data, verified, exclude=scene)
            table_fold = predictors(train_scenes, train)
            for uid, item in data.items():
                if item["scene"] != scene:
                    continue
                record = make_record(item, table_fold)
                if item["acquired"]:
                    record["labels"] = verified[uid]["labels"]
                records.append(record)
        summaries[mode] = dict(summary=report(records), records=records)
    save(model, dict(method="verified paired view value; fixed detector-study priors, cost, uncertainty rule",
                     endpoint="real verifier yes on achieved top box >=.80, with +1 same source legal, -1 zero legal overlap",
                     source_sha=verification["source_sha"], geometry_sha=digest(geometry), verifier_sha=digest(endpoints),
                     code_sha=digest(Path(__file__)), geometry_implementation=implementation, models=variants,
                     fit_uids=sorted(verified), fit_scenes=scenes, primitive_cost=PRIMITIVE_COST, priors=PRIORS,
                     bootstrap=N_BOOT))
    save(crossfit, dict(model_sha=digest(model), results=summaries))


def apply(source, geometry, reviews, model, output, relation):
    # The input verdict file is projected by the auditor to source rows only.
    rows, geo, implementation = read_run(source, geometry)
    m = json.loads(model.read_text())
    if digest(Path(__file__)) != m["code_sha"] or implementation != m["geometry_implementation"]:
        raise ValueError("Frozen method changed")
    scenes = {r["scene"] for r in rows}
    if relation == "new_scenes" and scenes.intersection(m["fit_scenes"]):
        raise ValueError("Training and development share a scene")
    if relation == "same_scenes_new_starts" and not scenes.issubset(m["fit_scenes"]):
        raise ValueError("Unexpected fit scene")
    if set(geo).intersection(m["fit_uids"]):
        raise ValueError("Repeated training episode")
    source_reviews = json.loads(reviews.read_text())
    if source_reviews["source_sha"] != digest(source/"outcomes.jsonl"):
        raise ValueError("Source review identity differs")
    verdicts = source_reviews["verdicts"]
    expected = {r["row_sha256"] for r in rows if r["acquired"]
                and r["prefix"][-1]["target_boxes"][0]["confidence"] >= .8}
    if set(verdicts) != expected or not set(verdicts.values()) <= {"yes", "no", "invalid"}:
        raise ValueError("Source review coverage or vocabulary differs")
    predictions = {}
    for mode, frozen in m["models"].items():
        data = features_only(rows, geo, verdicts, mode)
        table = predictors(m["fit_scenes"], frozen)
        predictions[mode] = [make_record(item, table) for item in data.values()]
    save(output, dict(model_sha=digest(model), source_sha=source_reviews["source_sha"],
                      source_reviews_sha=digest(reviews), relation=relation, predictions=predictions))


def project_existing(endpoints, output):
    archive = json.loads(endpoints.read_text())
    result = {}
    for r in archive["records"]:
        if not r["acquired"]:
            continue
        entry = r["labels"]["stay"]
        if entry["measured_review"] is not None:
            result[r["row_sha256"]] = entry["measured_review"]
    save(output, dict(source_sha=archive["source_sha"], verdicts=result,
                      provenance_sha=digest(endpoints), scope="only previously issued source-camera verdict"))


def evaluate(choices, endpoints, output):
    from value_report import report
    predictions, archive = [json.loads(p.read_text()) for p in (choices, endpoints)]
    if predictions["source_sha"] != archive["source_sha"]:
        raise ValueError("Different source populations")
    actual = {r["row_sha256"]: r for r in archive["records"]}
    results = {}
    for mode, items in predictions["predictions"].items():
        if len(items) != len(actual) or set(actual) != {r["row_sha256"] for r in items}:
            raise ValueError("Incomplete or duplicate camera selection")
        for r in items:
            labels = actual[r["row_sha256"]]
            if r["acquired"] != labels["acquired"]:
                raise ValueError("Changed source trigger")
            if r["acquired"]:
                r["labels"] = labels["labels"]
                if r["source_verdict"] != labels["labels"]["stay"]["measured_review"]:
                    raise ValueError("Selected action used a different source-camera verdict")
        results[mode] = report(items)
    save(output, dict(choices_sha=digest(choices), outcomes_sha=digest(endpoints), summary=results))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="cmd", required=True)
    train = subs.add_parser("fit")
    for name in ("source", "geometry", "endpoints", "model", "crossfit"):
        train.add_argument(name, type=Path)
    test = subs.add_parser("apply")
    for name in ("source", "geometry", "source_reviews", "model", "output"):
        test.add_argument(name, type=Path)
    test.add_argument("--relation", choices=("new_scenes","same_scenes_new_starts"), required=True)
    proj = subs.add_parser("project_existing")
    proj.add_argument("endpoints", type=Path)
    proj.add_argument("output", type=Path)
    evaluate_parser = subs.add_parser("evaluate")
    for name in ("choices", "endpoints", "output"):
        evaluate_parser.add_argument(name, type=Path)
    a = p.parse_args()
    if a.cmd == "fit":
        fit(a.source, a.geometry, a.endpoints, a.model, a.crossfit)
    elif a.cmd == "apply":
        apply(a.source, a.geometry, a.source_reviews, a.model, a.output, a.relation)
    elif a.cmd == "project_existing":
        project_existing(a.endpoints, a.output)
    else:
        evaluate(a.choices, a.endpoints, a.output)
