"""Exact terminal intervention on original prefixes; no thresholds are fit here."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def contrast(events):
    contrasts = {}
    for label, condition in (
            ("baseline", lambda r: False),
            ("always_stop", lambda r: True),
            ("any_forward_under_1cm", lambda r: r["n_nearly_fixed_lt1cm"] > 0),
            ("oracle_if_pose_legal", lambda r: bool(r["stop_success"]))):
        applied = [r for r in events if condition(r)]
        n01 = sum(int(r["stop_success"] and not r["original_success"]) for r in applied)
        n10 = sum(int(r["original_success"] and not r["stop_success"]) for r in applied)
        contrasts[label] = dict(applied=len(applied), recovered=n01, regressed=n10,
                                net_recovered=n01 - n10,
                                sum_delta_spl=sum(r["stop_spl"] - r["original_spl"] for r in applied),
                                sum_delta_steps=sum(r["stop_steps"] - r["original_steps"] for r in applied),
                                sum_delta_path_m=sum(r["stop_path_m"] - r["original_path_m"] for r in applied))
    return contrasts


def describe(rows):
    return dict(n=len(rows), forward=sum(r["n_forward"] for r in rows),
                near_zero_forward=sum(r["n_nearly_fixed_lt1cm"] for r in rows),
                any_near_zero=sum(r["n_nearly_fixed_lt1cm"] > 0 for r in rows),
                any_over_20cm=sum(r["n_forward_translation_gt20cm"] > 0 for r in rows),
                walk_m_min_median_max=[min(r["walked"] for r in rows),
                                       median(r["walked"] for r in rows), max(r["walked"] for r in rows)],
                window_entirely_navigate=sum(r["navigation_mode_steps"] == 21 for r in rows),
                previous_21_vs_revoke=dict(Counter(f"{int(bool(r['prior_legal_steps']))}_to_{int(r['legal'])}"
                                                    for r in rows)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("videos", type=Path)
    args = p.parse_args()
    selected = {}
    for source in ("bad_stop_true_positive", "false_negative"):
        for file in (args.videos / source).glob("*.mp4"):
            m = re.match(r"^([a-zA-Z0-9]+)_ep(\d+)_", file.name)
            if m is None:
                raise ValueError(file)
            uid = f"{m[1]}:{int(m[2])}"
            if uid in selected:
                raise ValueError(f"Duplicate file for {uid}")
            selected[uid] = source
    folder = args.folder
    events = read(folder.parent / "aggregates/decision_forks_01/stop_cases.json")
    endpoints = {row[0]:dict(zip(events["columns"],row)) for row in events["cases"]}
    obs = {r["uid"]:r for r in read(folder/"pre_revocation_motion.json")["records"]}
    native = {r["uid"]:r for r in read(folder/"pre_revocation_travel.json")["records"]}
    if set(obs) != set(native) or set(native) != set(endpoints) or len(selected) != 92:
        raise ValueError("Input identity mismatch")
    rows = []
    for uid, r in native.items():
        v = endpoints[uid]
        if (r["t"] != obs[uid]["first_revocation"] or r["legal"] != bool(v["stop_success"])
                or r["t"] != v["decision_step"] or r["original_success"] != v["original_success"]):
            raise ValueError(uid)
        rows.append({**r, **obs[uid], **v})
    subsets = {"all_89":rows, "in_named_92":[r for r in rows if r["uid"] in selected]}
    print(json.dumps({k:dict(signal=describe(rs), contrasts=contrast(rs)) for k,rs in subsets.items()},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
