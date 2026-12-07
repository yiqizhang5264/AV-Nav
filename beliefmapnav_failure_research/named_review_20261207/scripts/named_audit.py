"""Read the two named folders locally; join their immutable manifest to the server traces."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
from itertools import groupby
import json
from pathlib import Path
import re


def lines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        yield from (json.loads(line) for line in handle if line.strip())


def save(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=1, allow_nan=False)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def inventory(layout, out):
    manifest = {(r["scene"], str(r["episode_id"])): r for r in lines(layout / "manifest.jsonl")}
    verified = {r["video"]: r for r in lines(layout / "verified.jsonl")}
    result = {}
    for label in ["bad_stop_true_positive", "false_negative"]:
        for video in sorted((layout / label).glob("*.mp4")):
            match = re.fullmatch(r"([A-Za-z0-9]+)_ep(\d+)_maps_4plus3(.*)\.mp4", video.name)
            scene, ep, comment = match.groups()
            row = manifest[scene, ep]
            check = verified[row["video"]]
            uid = f"{scene}:{ep}"
            assert uid not in result and row["failure_reason"] == label
            assert row["frame_count"] == check["frames"] and video.stat().st_size == check["bytes"]
            result[uid] = dict(filename=video.name, note=comment, label=label, canonical=row["video"],
                               source=row["source"], frames=check["frames"], bytes=check["bytes"],
                               sha256=digest(video))
    save(out, result)


def ranges(values):
    runs = []
    for _, group in groupby(enumerate(values), lambda item: item[1] - item[0]):
        run = [v for _, v in group]
        runs.append([run[0], run[-1]])
    return runs


def lookup(path):
    return {r["episode_uid"]: r for r in lines(path)}


def scan(research, layout, names, out):
    diagnostic = research / "diagnostics"
    with (research/"data/episode_master_index.csv").open() as f:
        master = {r["episode_uid"]:r for r in csv.DictReader(f)}
    geo = lookup(diagnostic/"full_opportunities_01/episodes.jsonl")
    terminal = lookup(diagnostic/"stage_c_attribution_01/failure_module_evidence.jsonl")
    triggers = {r["episode_uid"]:r for r in json.loads((diagnostic/"invalidation_stop_01/triggers.json").read_text())}
    named = json.loads(names.read_text(encoding="utf-8-sig"))
    results, population = {}, []
    for episode in lines(diagnostic/"module_events_02/timeline.jsonl.gz"):
        uid = episode["episode_uid"]
        g, m, rows = geo[uid], master[uid], episode["rows"]
        events = defaultdict(list)
        modes = defaultdict(list)
        turns, pitch = [], []
        a = [r["action"] for r in rows]
        for t,r in enumerate(rows):
            assert t == r["policy_step"]
            modes[r["mode"]].append(t)
            for key in {e["event"] for e in r["events"]} | set(r["derived_signals"]):
                events[key].append(t)
            if t and {a[t-1],a[t]} == {2,3}:
                turns.append(t)
            if a[t] in (4,5):
                pitch.append([t,a[t],r["mode"],r["action_line"]])
        opp = g["opportunities"]
        signals = {"class_cloud":bool(events["map_post_true"]), "navigate":bool(modes["navigate"]),
                   "invalidated":bool(events["goal_invalidation"]), "candidate_print":bool(events["detected_candidate_print"]),
                   "ever_legal":opp["ever_inside"], "pitch":bool(pitch),
                   "stair":any(len(ts) for mode,ts in modes.items() if "stair" in mode),
                   "has_immediate_lr_reversal":bool(turns),
                   "no_frontier":bool(events["frontier_stop_current_floor"] or events["frontier_stop_all_floors"])}
        population.append(dict(uid=uid, scene=g["scene_id"],goal=g["target_category"], success=g["success"],
                               version=m["policy_sha256"], initial=g["start_info_distance_m"], signals=signals))
        if uid not in named:
            continue
        media=named[uid]
        assert not g["success"] and m["failure_reason"]==media["label"] and Path(m["image_dir"])==Path(media["source"])
        assert media["frames"]==len(rows)==int(m["image_frame_count"])
        assert digest(layout/media["canonical"])==media["sha256"]
        actual = sorted(int(x.stem) for x in Path(m["image_dir"]).glob("*.jpg"))
        assert actual == list(range(len(rows)))
        stats = terminal[uid]
        steps=set([0,len(rows)-1,opp["min_pre_step"]])
        if opp["first_step"] is not None:
            steps.add(opp["first_step"])
        for seq in [modes["navigate"],events["detected_candidate_print"],events["map_post_true"],events["goal_invalidation"]]:
            if seq: steps.update([seq[0],seq[-1]])
        for mode in modes:
            if modes[mode] and "stair" in mode: steps.add(modes[mode][0])
        sel={k:ranges(v) for k,v in events.items() if v}
        metrics=json.loads(m["metrics_json"])
        result=dict(scene=g["scene_id"],goal=g["target_category"],version=m["policy_sha256"], frames=len(rows),
                    stdout=episode["stdout_path"],stdout_span=[g["stdout_start_line"],g["stdout_stats_line"]],
                    image=m["image_dir"],log_label=m["failure_reason"],terminal=stats["L2"],terminal_module=stats["terminal_module"],
                    last_action=rows[-1]["action"],last_mode=rows[-1]["mode"],terminal_lf=stats["terminal_action_lf"],
                    terminal_branch_lf=stats["terminal_branch_lf"],rho=stats["policy_xy_m"],end=g["logged_pre_m"],
                    initial=g["start_info_distance_m"], min_d=opp["min_pre_m"], min_t=opp["min_pre_step"],
                    height_range=g["height_range_m"],distance_traveled=g["replay_path_length_m"], legal=opp["intervals"],
                    mode_counts={k:len(v) for k,v in modes.items() if v},mode_runs={k:ranges(v) for k,v in modes.items() if v},
                    event_runs=sel, event_steps={k:len(v) for k,v in events.items() if v},
                    pitch=pitch, turn_pairs=len(turns),turn_runs=ranges(turns),signals=signals,
                    trace_sha=g["actions_sha256"],config_sha=g["config_sha256"],dataset_sha=g["dataset_sha256"],
                    metrics=metrics, source_rows=[rows[t] for t in sorted(steps)])
        if uid in triggers:
            tr=triggers[uid]
            result["stop_test"]={k:tr[k] for k in ["step","pre_stop_distance_m","original","stop"]}
        results[uid]=result
    assert len(results)==len(named) and len(population)==2000
    matches={}
    for uid, r in results.items():
        support=[c for c in population if c["success"] and (c["scene"],c["goal"],c["version"])==(r["scene"],r["goal"],r["version"])]
        if support:
            matches[uid]=min(support,key=lambda c:(abs(c["initial"]-r["initial"]),c["uid"]))
    save(out/"episodes.json",results)
    save(out/"cohort.json",dict(counts={str(s):dict(Counter(k for r in population if r["success"]==s for k,v in r["signals"].items() if v)) for s in [0,1]},
                                matches=matches,selected=len(results),controls=len({r["uid"] for r in matches.values()})))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="action",required=True)
    inv=sub.add_parser("inventory")
    inv.add_argument("layout",type=Path); inv.add_argument("out",type=Path)
    audit=sub.add_parser("scan")
    for label in ["research","layout","names","out"]:
        audit.add_argument(label,type=Path)
    args=p.parse_args()
    if args.action=="inventory": inventory(args.layout,args.out)
    else: scan(args.research,args.layout,args.names,args.out)
