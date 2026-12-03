"""Freeze matched first-entry windows and minimum-distance windows for a module evidence audit."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import json
from pathlib import Path

from build_episode_index import checksum
from match_opportunity_entry_modes import eligible_decisions, match
from prepare_review_packets import six_steps, write_csv
from select_decision_pilot import ordering
from summarize_full_opportunities import keyed, read_csv, read_jsonl


ENTRY = ("failure_only_navigate", "success_only_navigate", "both_navigate", "neither_navigate")
BANDS = ("radius_to_lt_0.5m", "0.5_to_lt_1m", "1_to_lt_3m", "3m_or_more")


def entry_stratum(f_mode, s_mode):
    if f_mode == "navigate":
        return "both_navigate" if s_mode == "navigate" else "failure_only_navigate"
    return "success_only_navigate" if s_mode == "navigate" else "neither_navigate"


def prior_uids(path):
    rows = read_jsonl(path) if path.suffix == ".jsonl" else read_csv(path)
    ids = set()
    for row in rows:
        if "episode_uid" in row:
            ids.add(row["episode_uid"])
        elif "case_uid" in row:
            ids.add(row["case_uid"])
            if row.get("control_uid"):
                ids.add(row["control_uid"])
        else:
            raise ValueError(f"Unrecognized prior identity in {path}")
    return ids


def select(master, measured, pairs, prior, seed):
    idx, replay = keyed(master), keyed(measured)
    decisions, coverage = eligible_decisions(master, measured)
    expected, unmatched = match(decisions)
    expected_by_failure = {p["failure_uid"]: p for p in expected}
    if len(pairs) != len(expected) or {p["failure_uid"] for p in pairs} != set(expected_by_failure):
        raise ValueError("Pair CSV does not cover exactly the original supported eligible failures")
    if not prior <= idx.keys():
        raise ValueError("Prior pilot includes unknown episode identities")
    entry_groups, never_groups, controls = defaultdict(list), defaultdict(list), defaultdict(list)
    for p in pairs:
        e = expected_by_failure[p["failure_uid"]]
        for k in ("success_uid", "failure_mode", "success_mode", "scene_id", "stdout_path", "category"):
            if p[k] != e[k]:
                raise ValueError(f"Pair identity or first mode mismatch for {p['failure_uid']}: {k}")
        entry_groups[entry_stratum(p["failure_mode"],p["success_mode"])].append(p)
    for uid, r in replay.items():
        if r["status"] != "aligned":
            continue
        s = idx[uid]
        if r["success"] == 1:
            controls[(s["scene_id"], s["target_category"], s["stdout_path"])].append(uid)
        elif not r["opportunities"]["ever_inside"]:
            distance = r["opportunities"]["min_pre_m"]
            if not r["radius_m"] <= distance or not 0 < r["radius_m"] < .5:
                raise ValueError(f"Inconsistent pre-decision minimum for {uid}")
            never_groups[BANDS[sum(distance >= t for t in (.5,1,3))]].append(uid)

    windows, links, by_uid = {}, [], defaultdict(list)
    scenes = Counter()
    scene_flow = {}
    def window(uid, kind, center):
        if uid in windows:
            if (windows[uid]["anchor_kind"],windows[uid]["center_step"]) != (kind,center):
                raise ValueError(f"Conflicting requested windows on {uid}")
            return
        r, s = replay[uid], idx[uid]
        op, n = r["opportunities"], r["action_count"]
        if not 0 <= center < n:
            raise ValueError("Anchor outside decision sequence")
        first, last = max(0, center-5), min(n-1,center+5)
        steps = six_steps(first,center,last)
        d = r["cached_distance_trace_m"][:-1]
        minimum, first_min = op["min_pre_m"], op["min_pre_step"]
        if len(d) != n or minimum != min(d) or first_min != d.index(minimum):
            raise ValueError("Minimum or first minimum locator differs from the archived trace")
        windows[uid] = dict(episode_uid=uid, side="success" if r["success"] else "failure",
                            scene_id=s["scene_id"], target_category=s["target_category"], prior_pilot=uid in prior,
                            anchor_kind=kind, first_window_step=first, center_step=center, last_window_step=last,
                            sample_steps_json=json.dumps(steps), center_distance_m=d[center], minimum_pre_m=minimum,
                            tied_pre_minimum_count=sum(v == minimum for v in d), first_min_step=first_min,
                            last_min_step=max(t for t,v in enumerate(d) if v == minimum), policy_actions=n,
                            final_action=r["final_action"], last_pre_env_distance_m=r["logged_pre_m"],
                            terminal_env_distance_m=r["logged_post_m"], original_image_dir=s["image_dir"],
                            stdout_path=s["stdout_path"], stdout_start_line=s["stdout_start_line"],
                            stdout_stats_line=s["stdout_stats_line"], start_distance_m=s["initial_geodesic_distance"])

    def link(label, failure, success, role):
        gap = (abs(Decimal(idx[failure]["initial_geodesic_distance"]) -
                   Decimal(idx[success]["initial_geodesic_distance"])) if success else "")
        row = dict(stratum=label, failure_uid=failure, success_uid=success, scene_id=idx[failure]["scene_id"],
                   target_category=idx[failure]["target_category"], abs_pair_distance_gap_m=gap, relationship=role)
        links.append(row)
        by_uid[failure].append((label,success))
        if success:
            by_uid[success].append((label,failure))

    for group in ENTRY:
        pool = list(entry_groups[group])
        take = len(pool) if group == "failure_only_navigate" else min(3,len(pool))
        local_scene = Counter()
        for _ in range(take):
            def rank(pair):
                f, s = pair["failure_uid"], pair["success_uid"]
                scene = pair["scene_id"]
                return (s in windows, local_scene[scene], scenes[scene],
                        int(f in prior)+int(s in prior), ordering(seed,group,f))
            p = min(pool,key=rank)
            pool.remove(p)
            f, s = p["failure_uid"], p["success_uid"]
            for uid in (f,s):
                window(uid,"first_eligible_decision",replay[uid]["opportunities"]["first_step"])
            link(group, f, s, "both_at_own_first_entry")
            scenes[p["scene_id"]] += 1
            local_scene[p["scene_id"]] += 1
        scene_flow[group] = dict(available=Counter(p["scene_id"] for p in entry_groups[group]),selected=local_scene)

    for group in BANDS:
        pool = list(never_groups[group])
        selected, local_scene = [], Counter()
        for _ in range(min(3,len(pool))):
            def rank(uid):
                scene = idx[uid]["scene_id"]
                return (local_scene[scene],scenes[scene],uid in prior,ordering(seed,group,uid))
            uid = min(pool,key=rank)
            pool.remove(uid)
            selected.append(uid)
            scenes[idx[uid]["scene_id"]] += 1
            local_scene[idx[uid]["scene_id"]] += 1
            window(uid,"first_attainment_of_minimum",replay[uid]["opportunities"]["min_pre_step"])
        # Choose one of the already sampled failures using the fixed seeded order; case sampling
        # does not depend on whether a matched temporal reference is available.
        control_pair = None
        for f in sorted(selected,key=lambda uid:ordering(seed,group+":reference",uid)):
            row = idx[f]
            key = row["scene_id"], row["target_category"], row["stdout_path"]
            options = [s for s in controls[key] if s not in windows]
            if not options:
                continue
            s = min(options,key=lambda uid:(abs(Decimal(row["initial_geodesic_distance"]) -
                                                Decimal(idx[uid]["initial_geodesic_distance"])),
                                            ordering(seed,f,uid)))
            source = windows[f]
            step = round(source["center_step"]/(source["policy_actions"]-1)*(replay[s]["action_count"]-1))
            window(s,"matched_fraction_of_issued_actions",step)
            control_pair = f,s
            break
        for f in selected:
            s = control_pair[1] if control_pair and control_pair[0] == f else ""
            link(group,f,s,"same_context_fractional_time" if s else "unpaired_never_eligible_case")
        scene_flow[group] = dict(available=Counter(idx[u]["scene_id"] for u in never_groups[group]),
                                 selected=local_scene,has_temporal_reference=control_pair is not None)

    for uid, r in windows.items():
        memberships = by_uid[uid]
        r["slot"], r["comparison_uid"] = memberships[0]
        r["strata_json"] = json.dumps(sorted({label for label,_ in memberships}))
        r["linked_uids_json"] = json.dumps([other for _,other in memberships if other])
        r["reference_uses"] = len(memberships)
    design = dict(seed=seed, eligible_coverage=coverage, unmatched_eligible_failure_count=len(unmatched),
                  scene_flow=scene_flow, windows=len(windows), failure_windows=sum(not replay[u]["success"] for u in windows),
                  success_windows=sum(replay[u]["success"] for u in windows),
                  prior_pilot_source_uids=len(prior), previously_reviewed_selected_uids=sorted(prior & windows.keys()),
                  reused_window_uids={u:len(v) for u,v in by_uid.items() if len(v)>1},
                  method=[
                    "Take all failure-only navigate pairs and up to three pairs in each other entry-mode stratum. "
                    "Prioritize unused control UID, underrepresented scene in stratum then overall, fewer previously reviewed identities, then seeded hash.",
                    "Select up to three distinct never-eligible failures per pre-decision minimum-distance band. "
                    "Prioritize underrepresented scene in stratum then overall, new identity, then seeded hash. "
                    "Assign up to one unused, nearest-start-distance success per band within the same scene, target, and attempt.",
                    "The first exact minimum is an outcome-informed anchor for a never-eligible failure; the minimum may repeat for many steps. "
                    "The success temporal reference is the aligned fraction of decision indices, which need not represent the same exposure or mode. "
                    "The first entry and closest approach do not identify the cause of the earlier navigation trajectory.",
                    "This seed-reproducible, scene-diversified case review does not estimate population prevalence."])
    return list(windows.values()), links, design


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "episodes", "pairs", "out"):
        p.add_argument(name,type=Path)
    p.add_argument("--prior",type=Path,action="append",default=[])
    p.add_argument("--seed",type=int,default=20261203)
    a = p.parse_args()
    prior = {uid for path in a.prior for uid in prior_uids(path)}
    windows, links, design = select(read_csv(a.index),read_jsonl(a.episodes),read_csv(a.pairs),prior,a.seed)
    if not windows:
        raise ValueError("No reviewable windows")
    a.out.mkdir(parents=True, exist_ok=False)
    write_csv(a.out/"pilot.csv",windows)
    write_csv(a.out/"links.csv",links)
    sources = [a.index,a.episodes,a.pairs,*a.prior,Path(__file__)]
    design["input_sha256"] = {str(f):checksum(f) for f in sources}
    design["output_sha256"] = {f:checksum(a.out/f) for f in ("pilot.csv","links.csv")}
    (a.out/"design.json").write_text(json.dumps(design,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:design[k] for k in ("windows","failure_windows","success_windows","output_sha256")}))


if __name__ == "__main__":
    main()
