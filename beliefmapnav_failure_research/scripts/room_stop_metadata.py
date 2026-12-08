"""Check the episode-level stop label against executed actions and stair-mode returns."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from build_episode_index import checksum, results


def check(arm):
    stream=[json.loads(l) for l in (arm/"fork.jsonl").read_text().splitlines()]
    actions={e["t"]:e for e in stream if e["event"]=="action"}
    src=Path(json.loads((arm/"launch.json").read_text())["policy_root"])
    log=arm/"worker.log";t=0
    flags=[]
    for i,l in enumerate(log.read_text(errors="replace").splitlines(),1):
        m=re.match(r"^Step: (\d+) ",l)
        if m:t=int(m[1])+1
        if l.strip()=="Might false recognize down stairs, change to other mode.":
            e=actions[t]
            flags.append(dict(t=t,stdout_line=i,mode=e["mode"],actual=e["applied"],natural=e["native"],
                              robot_xy=e["robot_xy"],aim=e["aim"],
                              distance_m=float(np.linalg.norm(np.subtract(e["robot_xy"],e["aim"])))))
    outcome=results(arm/"final_result.txt")[0]
    return dict(uid=stream[0]["uid"],arm=stream[0]["arm"],outcome=outcome,
              actual_stop_steps=[t for t,r in actions.items() if r["applied"]==0],
              proposed_stop_steps=[t for t,r in actions.items() if r["native"]==0],
              stair_stop_replacements=flags,last_action=actions[max(actions)]["applied"],
              first_target_navigation=next((t for t,r in actions.items() if r["mode"]=="navigate"),None),
              action_tape_sha256=checksum(arm/"fork.jsonl"),log_sha256=checksum(log),sources={
              f:checksum(src/f) for f in ("vlfm/policy/base_objectnav_policy.py","vlfm/utils/episode_stats_logger.py")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path)
    p.add_argument("arm",nargs="+",type=Path);a=p.parse_args()
    facts=[check(d) for d in a.arm]
    with a.out.open("x") as f:json.dump(facts,f,indent=2)
