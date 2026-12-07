"""Read-only audit of the 21 pre-revocation actions in each first count-21 event.

Usage on the research server:
  python audit_pre_revocation_motion.py /home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research
Stdout is a JSON dataset. This calculation does not change the evaluated policy.
"""
import csv
import gzip
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        hasher = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def audit(root):
    timeline = root / "diagnostics/module_events_02/timeline.jsonl.gz"
    trigger_file = root / "diagnostics/invalidation_stop_01/triggers.json"
    index_file = root / "data/episode_master_index.csv"
    with index_file.open(encoding="utf-8") as stream:
        episodes = {r["episode_uid"]: r for r in csv.DictReader(stream)}
    with trigger_file.open(encoding="utf-8") as stream:
        triggers = json.load(stream)
    if isinstance(triggers, list):
        triggers = {r["episode_uid"]: r for r in triggers}
    records = []
    with gzip.open(timeline, "rt", encoding="utf-8") as stream:
        for line in stream:
            entry = json.loads(line)
            uid = entry["episode_uid"]
            if uid not in triggers:
                continue
            trigger = triggers[uid]
            t = trigger["step"]
            rows = entry["rows"]
            original = episodes[uid]
            if (bytes.fromhex(trigger["actions_sha256"]) != hashlib.sha256(
                    bytes(row["action"] for row in rows)).digest()
                    or original["stdout_path"] != entry["stdout_path"]
                    or original["stdout_path"] != trigger["stdout_path"]):
                raise ValueError(f"Trajectory or log mismatch for {uid}")
            # Near-count increments can persist across interruptions. The window
            # is a fixed last-21-action descriptor, not the causal counter span.
            start = max(0, t - 21)
            window = rows[start:t]
            actions = Counter(r["action"] for r in window)
            anchor = trigger["all_trigger_events"][0]
            if ([r["policy_step"] for r in window] != list(range(start, t))
                    or rows[t]["policy_step"] != t or anchor["t"] != t
                    or anchor["action_lf"] != rows[t]["action_line"]
                    or not abs(rows[t]["distance_m"] - trigger["pre_stop_distance_m"]) < 1e-5
                    or t < 21):
                raise ValueError(f"Invalid decision anchor for {uid}")
            margin = trigger["radius_m"]
            if margin != 0.1 or bool(trigger["stop"]["success"]) != (rows[t]["distance_m"] < margin):
                raise ValueError(f"Stop protocol mismatch for {uid}")
            can_stop = [r["policy_step"] for r in window if r["distance_m"] < margin]
            records.append(dict(uid=uid, original_success=int(original["success"]),
                                goal=original["target_category"], first_revocation=t,
                                decision_log_line=anchor["action_lf"], window_start=start,
                                action_counts=dict(sorted(actions.items())),
                                forward_count=actions[1], only_yaw=actions[2] + actions[3] == len(window),
                                navigation_mode_steps=sum(r["mode"] == "navigate" for r in window),
                                legal_at_revocation=bool(trigger["stop"]["success"]),
                                prior_legal_steps=can_stop, pre_revocation_m=rows[t]["distance_m"]))
    if len(records) != 89 or len(episodes) != 2000 or len({r["uid"] for r in records}) != len(triggers):
        raise ValueError("Unexpected population or duplicate trajectory")
    return dict(inputs_sha256={str(p.relative_to(root)): digest(p)
                               for p in (index_file, trigger_file, timeline)},
                records=sorted(records, key=lambda r: r["uid"]))


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), sort_keys=True, ensure_ascii=True))
