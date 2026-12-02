"""Join frozen visual readings to historical decision windows. Never impute an observer's label."""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path

from paired_pilot import read_rows, summarize
from prepare_review_packets import write_csv


VOCAB = {"target_appearance": {"clear", "uncertain", "absent"},
         "visible_overlay": {"present", "uncertain", "absent"}}


def frame_map(rows):
    result = {(r["window"], int(r["frame"])): r for r in rows}
    if len(result) != len(rows):
        raise ValueError("Repeated window/frame key")
    return result


def actions_for_pilot(index, pilot):
    files = defaultdict(dict)
    output = {}
    for r in pilot:
        uid = r["episode_uid"]
        episode = index[uid]
        files[episode["stdout_path"]][int(episode["stdout_start_line"])] = episode, r
    for file, starts in files.items():
        lines = []
        current = None
        with Path(file).open("rb") as f:
            for line_no, raw in enumerate(f, 1):
                if line_no in starts:
                    if current is not None:
                        raise ValueError("Overlapping stdout slices")
                    current = starts.pop(line_no)
                if current is None:
                    continue
                episode, r = current
                lines.append((line_no, raw.decode("utf-8", errors="replace")))
                if line_no == int(episode["stdout_stats_line"]):
                    log = io.StringIO()
                    stats = summarize(episode, r["side"], r["comparison_uid"], lines, log)
                    events = [json.loads(s) for s in log.getvalue().splitlines()]
                    if stats["policy_steps"] != int(r["policy_actions"]):
                        raise ValueError("Action count mismatch")
                    output[r["episode_uid"]] = events
                    current, lines = None, []
                    if not starts:
                        break
        if starts or current is not None:
            raise ValueError("Incomplete log slice")
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "pilot", "key", "reader_a", "reader_b", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    frozen = json.loads((a.reader_a.parent / "lock.json").read_text())["sha256"]
    for file in (a.reader_a, a.reader_b):
        if frozen.get(file.name) != hashlib.sha256(file.read_bytes()).hexdigest():
            raise ValueError(f"Review differs from pre-join record: {file.name}")
    key = frame_map(read_rows(a.key))
    readers = [frame_map(read_rows(f)) for f in [a.reader_a, a.reader_b]]
    for reader in readers:
        if reader.keys() != key.keys():
            raise ValueError("Missing or unexpected visual reading")
        if any(row[field] not in allowed for row in reader.values() for field, allowed in VOCAB.items()):
            raise ValueError("Unexpected label vocabulary")
    pilot = read_rows(a.pilot)
    index = {r["episode_uid"]:r for r in read_rows(a.index)}
    events = actions_for_pilot(index, pilot)
    pilot_uids = {r["episode_uid"] for r in pilot}
    if {r["episode_uid"] for r in key.values()} != pilot_uids or len(pilot_uids) != len(pilot):
        raise ValueError("Pilot/key mismatch")
    by_step = defaultdict(list)
    for uid, es in events.items():
        for e in es:
            by_step[uid, e["policy_step"]].append(e)
    conf = {k:Counter() for k in VOCAB}
    frames = []
    disagreements = defaultdict(set)
    for k, info in sorted(key.items()):
        uid, t = info["episode_uid"], int(info["decision_step"])
        es = by_step[uid,t]
        action, = [e for e in es if e["event"] == "chosen_action"]
        result = dict(window=k[0], frame=k[1], episode_uid=uid, policy_step=t, mode=action["mode"],
                      action=action["value"], stdout_action_line=action["stdout_line"], source_image=info["source_image"])
        for field in VOCAB:
            x,y = (r[k][field] for r in readers)
            result.update({field+"_A": x, field+"_B": y})
            conf[field][x,y] += 1
            if x != y:
                disagreements[field].add(k[0])
        result["printed_events_json"] = json.dumps([e for e in es if e["event"] != "chosen_action"])
        frames.append(result)
    windows = []
    for r in pilot:
        uid, center = r["episode_uid"], int(r["center_step"])
        action_list = [e for e in events[uid] if e["event"] == "chosen_action"]
        first,last = int(r["first_window_step"]),int(r["last_window_step"])
        view = [e for e in action_list if first <= e["policy_step"] <= last]
        at, = [e for e in view if e["policy_step"] == center]
        after = [e for e in action_list if e["policy_step"] > center]
        switch = next((e for e in after if e["mode"] != at["mode"]),None)
        navigate = next((e for e in after if e["mode"] == "navigate"),None)
        windows.append(dict(episode_uid=uid, slot=r["slot"], side=r["side"], center_step=center,
                            center_mode=at["mode"], center_action=at["value"], center_line=at["stdout_line"],
                            window_modes=dict(Counter(e["mode"] for e in view)),
                            first_subsequent_mode_change=switch, first_subsequent_navigate=navigate,
                            terminal_mode=action_list[-1]["mode"], terminal_action=action_list[-1]["value"],
                            terminal_step=action_list[-1]["policy_step"], stdout_path=r["stdout_path"]))
    a.out.mkdir(parents=True, exist_ok=False)
    write_csv(a.out/"frame_evidence.csv", frames)
    with (a.out/"window_evidence.jsonl").open("x") as f:
        for r in windows:
            f.write(json.dumps(r)+"\n")
    results = {k: dict(exact_agreements=sum(n for (x,y),n in c.items() if x == y), n=len(frames),
                       windows_with_disagreements=sorted(disagreements[k]),
                       confusion={x:{y:c[x,y] for y in sorted(VOCAB[k])} for x in sorted(VOCAB[k])}) for k,c in conf.items()}
    results["input_sha256"] = {str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in
                              (a.index, a.pilot, a.key, a.reader_a, a.reader_b)}
    with (a.out/"agreement.json").open("x") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({k:(v["exact_agreements"],v["n"]) for k,v in results.items() if k in VOCAB}))


if __name__ == "__main__":
    main()
