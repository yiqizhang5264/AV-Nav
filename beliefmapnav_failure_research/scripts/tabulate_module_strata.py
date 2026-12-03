"""Describe terminal controller mix by deployment, scene and category, and entry-window matching sensitivity."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from audit_module_events import csv_rows, keyed
from build_episode_index import checksum
from summarize_module_attribution import anchor_evidence


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("index","windows","terminal","pairs","out"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    master=keyed(csv_rows(a.index))
    terminal=keyed(csv_rows(a.terminal))
    if master.keys()!=terminal.keys():
        raise ValueError("Terminal rows do not match the master index")
    by_stratum=defaultdict(dict)
    observed={}
    with a.windows.open(encoding="utf-8") as f:
        for line in f:
            w=json.loads(line)
            uid=w["episode_uid"]
            r=master[uid]
            t=terminal[uid]
            if uid in observed or w["success"]!=int(r["success"]) or int(t["original_success"])!=w["success"]:
                raise ValueError(f"Unexpected episode at {uid}")
            observed[uid]=("map_post_true" in anchor_evidence(w)[1])
            for key,label in (("policy",w["policy_sha256"]),("scene",r["scene_id"]),("category",r["target_category"])):
                g=by_stratum[key].setdefault(label,dict(n=0,success=0,failure=0,failed_branches=Counter(),policy_basis=Counter()))
                g["n"]+=1
                g["policy_basis"]["manifest" if w["policy_sha256_basis"]=="suite_manifest" else "inferred"]+=1
                if w["success"]:
                    g["success"]+=1
                else:
                    g["failure"]+=1
                    g["failed_branches"][t["L2_terminal_branch"]]+=1
    if observed.keys()!=master.keys():
        raise ValueError("Partial window cohort")
    for strata in by_stratum.values():
        if sum(g["n"] for g in strata.values())!=len(master):
            raise ValueError("Incorrect stratum totals")
    pairs=csv_rows(a.pairs)
    disjoint={}
    for link in sorted(pairs,key=lambda x:(float(x["gap_m"]),x["failure_uid"])):
        disjoint.setdefault(link["success_uid"],link)
    variants={"all":pairs,"initial_gap_at_most_1m":[r for r in pairs if float(r["gap_m"])<=1],
              "one_failure_per_selected_control_smallest_gap":list(disjoint.values())}
    contrasts={}
    for label,links in variants.items():
        groups=defaultdict(Counter)
        for link in links:
            f,s=link["failure_uid"],link["success_uid"]
            for group in ("all",link["scene_id"]):
                g=groups[group]
                g["links"]+=1
                g["failure_positive"]+=int(observed[f])
                g["success_positive"]+=int(observed[s])
                g["failure_only"]+=int(observed[f] and not observed[s])
                g["success_only"]+=int(observed[s] and not observed[f])
        contrasts[label]=dict(groups)
    results=dict(by_stratum=by_stratum,matched_positive_cloud_sensitivity=contrasts,
        scope="Terminal branches among failures, with all episodes retained as the stratum denominator. "
              "The paired contrast is presence of a positive post-update class-map query in the anchor and five previous decisions.",
        sha256={str(f):checksum(f) for f in [a.index,a.windows,a.terminal,a.pairs,Path(__file__)]})
    with a.out.open("x",encoding="utf-8") as f:
        json.dump(results,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
