"""Freeze historical diagnostic pairs and their CPU-derived costs before any closed-loop run."""
import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path

from build_episode_index import checksum


def indexed(rows):
    result = {}
    for row in rows:
        uid = row["episode_uid"]
        if uid in result:
            raise ValueError(f"Duplicate identity: {uid}")
        result[uid] = row
    return result


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return indexed(csv.DictReader(f))


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    a = p.parse_args()
    files = [a.root/v for v in ("data/episode_master_index.csv",
             "diagnostics/module_events_02/episodes.jsonl","diagnostics/stage_c_terminal_01/terminal_evidence.csv",
             "diagnostics/stage_c_goal_identity_01/keys.jsonl")]
    master, events, terminal = read_csv(files[0]), indexed(read_jsonl(files[1])), read_csv(files[2])
    if not master.keys()==events.keys()==terminal.keys():
        raise ValueError("Incomplete source cohorts")
    identities = {u for group in read_jsonl(files[3]) if group["strict_all_same"] for u in group["uids"]}
    version = master["bxsVRursffK:83"]["policy_sha256"]
    available = [u for u in identities if master[u]["policy_sha256"] == version and
                 master[u]["policy_sha256_basis"] == "suite_manifest"]
    def stratum(u):
        r = master[u]
        return r["scene_id"],r["target_category"],r["stdout_path"]
    def gap(u,v):
        return abs(Decimal(master[u]["initial_geodesic_distance"])-Decimal(master[v]["initial_geodesic_distance"]))
    stairs = ("climb_stair","get_close_to_stair")
    controls = [u for u in available if master[u]["success"]=="1" and
                any(events[u]["mode_steps"].get(m,0) for m in stairs)]
    combinations = [(gap(u,v),u,v) for u in available if master[u]["success"]=="0" and
                    terminal[u]["L2_terminal_branch"]=="frontier_all_floors_empty"
                    for v in controls if stratum(u)==stratum(v)]
    _,first,second = min(combinations)
    pairs = []
    for wave,focus,f,s in [(1,"counter_invalidation","bxsVRursffK:83","bxsVRursffK:56"),
                           (2,"target_floor","bxsVRursffK:16","bxsVRursffK:84"),
                           (2,"frontier_exhaustion",first,second)]:
        if not ({f,s} <= set(available) and stratum(f)==stratum(s) and
                (master[f]["success"],master[s]["success"])==("0","1")):
            raise ValueError(f"Invalid diagnostic pair {f}, {s}")
        cases=[]
        for u in (f,s):
            r=master[u]
            cases.append(dict(uid=u,original_success=int(r["success"]),action_count=int(r["action_print_count"]),
                              terminal_branch=terminal[u]["L2_terminal_branch"], dataset_row_sha256=r["dataset_row_sha256"],
                              initial_geodesic_m=r["initial_geodesic_distance"]))
        pairs.append(dict(wave=wave,focus=focus,cases=cases,initial_gap_m=float(gap(f,s)),attempt=master[f]["stdout_path"]))
    waves={}
    for wave in (1,2):
        selected=[c for pair in pairs if pair["wave"]==wave for c in pair["cases"]]
        n = len(selected)*3
        actions = sum(c["action_count"] for c in selected)*3
        waves[wave]=dict(runs=n,actions_if_original_lengths=actions,
            worker_hours_if_original_lengths=[round(actions*t/3600,2) for t in (3.16,3.57)],
            worker_hours_if_all_500_at_upper_historical_mean=round(n*500*3.57/3600,2),
            rich_log_mib_at_4kib_per_step_if_all_500=round(len(selected)*500*4/1024,2))
    record=dict(status="design_only",release_policy_sha256=version,pairs=pairs,incremental_wave_estimates=waves,
                frontier_eligible_pair_count=len(combinations),cohort_note="Mechanism sentinels selected before new runs; no population prevalence inference.",
                arms=["A0_original","A1_original_repeat","L_original_with_observer"],
                input_sha256={str(f.relative_to(a.root)):checksum(f) for f in files},
                script_sha256=checksum(Path(__file__)))
    with a.output.open("x",encoding="utf-8") as f:
        json.dump(record,f,ensure_ascii=False,indent=2)
        f.write("\n")
    print(json.dumps(waves))


if __name__=="__main__":
    main()
