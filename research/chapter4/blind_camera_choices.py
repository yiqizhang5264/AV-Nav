"""Apply the verifier-calibrated policy using only a released pre-action table."""
import argparse
import json
from pathlib import Path

from conditional_value import design, make_record
from paired_value import predictors
from source_pair import digest, save


def apply(source, protocol, model, verdicts_file, verdict_release, out):
    m = json.loads(model.read_text())
    frozen_implementation = Path(__file__).with_name("conditional_value.py")
    if digest(frozen_implementation) != m["code_sha"]:
        raise ValueError("Model implementation differs from frozen fit")
    source_rows = list(map(json.loads, source.read_text().splitlines()))
    expected = {r["row_sha256"]: r for r in json.loads(protocol.read_text())["samples"]}
    if (len(expected) != len(source_rows) or {r["row_sha256"] for r in source_rows} != set(expected)
            or set(expected).intersection(m["fit_uids"])):
        raise ValueError("Unexpected, missing or repeated prospective starts")
    release = json.loads(verdict_release.read_text())
    if (digest(model) != release["model_sha256"] or digest(verdicts_file) != release["source_view_file_sha256"]
            or digest(protocol) != release["source_protocol_sha256"] or release["seed"] != 173):
        raise ValueError("Unbound source-verdict release")
    verdicts = json.loads(verdicts_file.read_text())
    required = {r["row_sha256"] for r in source_rows if r["acquired"]
                and r["prefix"][-1]["target_boxes"][0]["confidence"] >= .8}
    if set(verdicts) != required or not set(verdicts.values()) <= {"yes","no","invalid"}:
        raise ValueError("Incomplete or forced source review")
    outputs = {}
    for mode, table in m["models"].items():
        weighted = predictors(m["fit_scenes"], table)
        records = []
        for r in source_rows:
            uid = r["row_sha256"]
            if any(expected[uid][k] != r[k] for k in ("row_index", "category","scene")):
                raise ValueError("Source table does not match episode registry")
            if r["scene"] not in m["fit_scenes"] or expected[uid]["fold"]!="fit":
                raise ValueError("Panel differs from registered new starts in training scenes")
            item = {k:r[k] for k in ("row_sha256","row_index","category","scene","acquired")}
            if r["acquired"]:
                g = r["geometry"]
                if g["uid"] != uid or g["source_rgb"] != r["prefix"][-1]["rgb_sha256"]:
                    raise ValueError("Geometry is not bound to this pre-action image")
                ref, features = design(r["prefix"], r["frozen_ranks"]["scores"], g, verdicts.get(uid), mode)
                item.update(reference=ref, features=features, source_verdict=verdicts.get(uid))
            records.append(make_record(item, weighted))
        outputs[mode] = records
    save(out, dict(model_sha=digest(model), protocol_sha=digest(protocol), source_table_sha=digest(source),
                   source_reviews_sha=digest(verdicts_file), source_release_sha=digest(verdict_release),
                   relation="same_scenes_new_starts", predictions=outputs))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","protocol","model","verdicts","release","out"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    apply(args.source,args.protocol,args.model,args.verdicts,args.release,args.out)
