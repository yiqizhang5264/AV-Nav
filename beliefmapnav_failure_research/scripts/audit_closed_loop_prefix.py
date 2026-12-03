"""Localize paired prefix discrepancies without changing the frozen acceptance test."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from build_episode_index import checksum
from closed_loop_prefix import _read, compare_files


MISSING = object()
PHASES = ("begin", "pre_lookup", "finish", "branch")
EXPLANATIONS = {
    "input/observations": "Joint typed hash of original sensor mapping. Equality covers its contents; a difference alone does not identify RGB, depth or pose.",
    "voxels/active": "At begin: spatially sorted active block coordinates, embedding lookup indices, confidence/scales keys and values. At branch: also observed TSDF/color/weight and embedding bank/count. The joint hash does not distinguish a numeric perturbation, an embedding-index relabeling, or a semantic change.",
    "voxels/history": "Point-state pose and input buffers, counters and other navigation state separate from active tables.",
    "planner": "Solver state before the decision, including prior working paths and distance matrix.",
    "route_solver_calls": "Ordered solver inputs and outputs, combined. One-sided absence denotes different call occurrence.",
    "cupy_draws": "Ordered actual CuPy outputs in the deployed acceptance step. Different draw inputs, counts or values can contribute.",
    "policy_events": "Ordered policy event bundle with selected exact fields. Per-event observer rows below expose a separate rounded/logged subset.",
    "action": "Joint digest of issued action, mode and goal; see observer.issued_action for the integer alone.",
    "observer.rgb_sha256": "Individual raw RGB digests exist only when the observer saved a source mask for that camera. Joint-input digest covers additional frames.",
    "observer.xy": "Episodic XY rounded to six decimal places. Camera centres, floor and body height are also compared individually. Heading is contained in the joint observation.",
}


class Counts:
    def __init__(self):
        self.rows = {}

    def compare(self, group, phase, t, a=MISSING, b=MISSING):
        stat = self.rows.setdefault(group, dict(equal=0, different=0, control_only=0, treatment_only=0,
                                               unavailable=0, unobserved_both=0))
        if a is MISSING and b is MISSING:
            kind = "unobserved_both"
        elif a is MISSING:
            kind = "treatment_only"
        elif b is MISSING:
            kind = "control_only"
        elif a == "unavailable" or b == "unavailable":
            kind = "unavailable"
        else:
            kind = "equal" if a == b else "different"
        stat[kind] += 1
        if kind in ("different", "control_only", "treatment_only"):
            point = {"t": t, "phase": phase, "comparison": kind}
            stat.setdefault("first", point)
            stat["last"] = point


def _observer(path, uid):
    with path.open(encoding="utf-8") as src:
        header = json.loads(next(src))
        if header["uid"] != uid or header["schema"] != 1:
            raise ValueError("Observer UID or schema differs from prefix")
        rows = []
        for line in src:
            row = json.loads(line)
            if row["t"] != len(rows):
                raise ValueError("Observer clock is discontinuous")
            rows.append(row)
        return rows


def _camera(row, name):
    values = {view["camera"]: view[name] for view in row.get("views", []) if name in view}
    return values if values else MISSING


def _events_before_lookup(row):
    events = row["events"]
    indexes = [i for i, e in enumerate(events) if e["kind"] == "lookup"]
    if len(indexes) != 1:
        raise ValueError("Missing or ambiguous v2 lookup before the spatial gate")
    return events[:indexes[0]+1]


def _event_groups(stats, t, phase, events_a, events_b):
    labels = [[event["kind"] for event in events] for events in (events_a,events_b)]
    stats.compare("observer.event_order/" + phase, phase, t, *labels)
    def group(events):
        out = defaultdict(list)
        for e in events:
            out[e["kind"]].append(e)
        return out
    a,b = group(events_a),group(events_b)
    for kind in set(a) | set(b):
        stats.compare(f"observer.event/{phase}/{kind}", phase, t, a.get(kind,MISSING),b.get(kind,MISSING))


def _record_ledger(counts, phase, t, a, b):
    group_names = set(a) | set(b)
    if phase in ("finish", "branch"):
        group_names.update(("policy_events","cupy_draws","route_solver_calls"))
    for field in sorted(group_names):
        counts.compare(f"ledger.{phase}/{field}", phase, t, a.get(field,MISSING), b.get(field,MISSING))


def audit(control, treatment):
    prefixes = [arm/"prefix.jsonl" for arm in (control,treatment)]
    verdict = compare_files(*prefixes)
    ledgers = [_read(p) for p in prefixes]
    if any(l is None for l in ledgers):
        raise ValueError("Posthoc localization requires complete prefix ledgers")
    if ledgers[0][0]["uid"] != ledgers[1][0]["uid"] or verdict["status"] == "identity_or_schema_mismatch":
        raise ValueError("Cannot align different episode identities or configurations")
    uid = ledgers[0][0]["uid"]
    obs_paths = [arm/"observer.jsonl" for arm in (control,treatment)]
    oa,ob = (_observer(path,uid) for path in obs_paths)
    per_phase = [{(r["t"],r["phase"]):r["groups"] for r in l[1:-1]} for l in ledgers]
    a,b = per_phase
    max_t = min(max(t for t,phase in events) for events in per_phase)
    if min(len(oa),len(ob)) <= max_t:
        raise ValueError("Observer does not cover the paired prefix")
    counts = Counts()
    comparisons = defaultdict(int)
    for t in range(max_t+1):
        ra,rb = oa[t],ob[t]
        _record_ledger(counts, "begin", t, a[t,"begin"], b[t,"begin"])
        comparisons["begin"] += 1
        counts.compare("observer.xy","begin",t,ra["xy"],rb["xy"])
        for name in ("rgb_sha256","camera_xyz","gps_body_height","floor"):
            left,right = _camera(ra,name),_camera(rb,name)
            counts.compare("observer."+name,"pre_lookup",t,left,right)
            for camera in {v["camera"] for r in (ra,rb) for v in r.get("views",[])}:
                counts.compare(f"observer.camera{camera}/{name}","pre_lookup",t,
                               left.get(camera,MISSING) if left is not MISSING else MISSING,
                               right.get(camera,MISSING) if right is not MISSING else MISSING)
        counts.compare("observer.detector_summaries","pre_lookup",t,ra.get("detectors",MISSING),rb.get("detectors",MISSING))
        early_a,early_b = _events_before_lookup(ra),_events_before_lookup(rb)
        _event_groups(counts,t,"pre_lookup",early_a,early_b)
        if (t,"finish") in a and (t,"finish") in b:
            _record_ledger(counts, "finish", t, a[t,"finish"], b[t,"finish"])
            for k,field in (("issued_action","action"),("mode","mode"),("goal_after","goal_after")):
                counts.compare("observer."+k, "finish",t,ra[field],rb[field])
            _event_groups(counts,t,"finish",ra["events"][len(early_a):],rb["events"][len(early_b):])
            comparisons["finish"] += 1
        elif (t,"branch") in a and (t,"branch") in b:
            _record_ledger(counts, "branch", t, a[t,"branch"], b[t,"branch"])
            comparisons["branch"] += 1
    changed = [(name,s) for name,s in counts.rows.items() if "first" in s]
    changed.sort(key=lambda kv: (kv[1]["first"]["t"], PHASES.index(kv[1]["first"]["phase"]), kv[0]))
    inputs = {key: {"prefix_sha256":checksum(pp),"observer_sha256":checksum(op),
                    "branch_t":l[-1]["branch_t"],"fully_recorded_decisions":l[-1]["completed"],
                    "capture_gaps":l[-1]["gaps"]}
              for key,l,pp,op in zip(("control","treatment"),ledgers,prefixes,obs_paths)}
    return dict(uid=uid,frozen_criterion=verdict,inputs=inputs,paired_phases=dict(comparisons),
                last_comparable_onset=max_t, first_differences_in_time_order=[k for k,s in changed],
                by_group=dict(sorted(counts.rows.items())),group_meanings=EXPLANATIONS,
                interpretation="Counts are comparisons of aligned (decision, phase, field); different fields and phases on one decision are correlated. Once either arm branches, exclude its issued action and subsequent path. A hash discrepancy has no magnitude or direction. This localization changes no experiment verdict.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control",type=Path)
    parser.add_argument("treatment",type=Path)
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    result = audit(args.control,args.treatment)
    if args.out:
        with args.out.open("x",encoding="utf-8") as f:
            json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False)
            f.write("\n")
    else:
        print(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))


if __name__ == "__main__":
    main()
