"""Rank follow-up capture candidates in the historical ordered-handoff cohort."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

from build_episode_index import checksum


def screen(root, prior_wave):
    diagnostics=root/"diagnostics"
    cycles=diagnostics/"stage_c_cloud_handoff_01/positive_cycles.jsonl.gz"
    masterfile=root/"data/episode_master_index.csv"
    nativefile=diagnostics/"full_opportunities_01/episodes.jsonl"
    rhofile=diagnostics/"invalidation_rho_01/audit.json"
    with gzip.open(cycles,"rt",encoding="utf-8") as f:
        records=[json.loads(line) for line in f]
    handoffs=defaultdict(list)
    for r in records:
        if "ordered" in r["flags"]:
            handoffs[r["uid"]].append(r)
    with masterfile.open(encoding="utf-8-sig",newline="") as f:
        master={r["episode_uid"]:r for r in csv.DictReader(f) if r["episode_uid"] in handoffs}
    with nativefile.open(encoding="utf-8") as f:
        native={r["episode_uid"]:r for r in map(json.loads,f) if r["episode_uid"] in handoffs}
    rho={r["episode_uid"]:r for r in json.loads(rhofile.read_text())["cases"]}
    prior={}
    for file in sorted((prior_wave/"paired_02").glob("*/observer.jsonl")):
        with file.open(encoding="utf-8") as f:
            prior[json.loads(next(f))["uid"]]=str(file)
    windows=[diagnostics/d/"windows.jsonl" for d in ("semantic_anchor_01","semantic_followup_01",
             "semantic_smoke_01","semantic_windows_01","stage_c_semantic_01")]
    semantic=defaultdict(dict)
    for file in windows:
        with file.open(encoding="utf-8") as f:
            for w in map(json.loads,f):
                u=w["episode_uid"]
                if u not in handoffs or "error" in w:
                    continue
                if w["actions_sha256"]!=native[u]["actions_sha256"]:
                    raise ValueError(f"Unmatched semantic trace: {u}")
                for fr in w["frames"]:
                    if fr["historical_semantics"] is not None:
                        t=fr["step"]
                        n=fr["historical_semantics"]["target_pixels"]
                        if t in semantic[u] and semantic[u][t]!=n:
                            raise ValueError(f"Conflicting semantic frame: {u} {t}")
                        semantic[u][t]=n
    candidates=[]
    for u,events in handoffs.items():
        a,n=master[u],native[u]
        if len(events)!=1:
            raise ValueError(f"Expected one ordered handoff in this archived cohort: {u}")
        e=events[0]
        t=e["step"]
        if (e["stdout"]!=a["stdout_path"] or n["stdout_path"]!=a["stdout_path"] or n["status"]!="aligned"
                or int(a["success"])!=e["success"] or rho[u]["t"]!=t or rho[u]["stdout_path"]!=e["stdout"]):
            raise ValueError(f"Mismatched archived case: {u}")
        later=[r for r in records if r["uid"]==u and r["step"]>t and "positive_explore_no_ordered_print" in r["flags"]]
        key=hashlib.sha256(("bmn-negative-control-20261203|"+u).encode("utf-8")).hexdigest()
        candidates.append(dict(uid=u,scene=a["scene_id"],target=a["target_category"],success=e["success"],
            step=t,step_lf=e["action_lf"],prints=e["prints"],stdout=e["stdout"],image_dir=a["image_dir"],
            config_sha256=n["config_sha256"],policy_sha256=a["policy_sha256"],rank_hash=key,
            initial_geodesic_m=float(a["initial_geodesic_distance"]),prior_observer=prior.get(u),
            post_proxy_steps=[l["step"] for l in later],post_proxy_step_lf=[l["action_lf"] for l in later],
            aligned_historical_visibility=semantic[u]))
    candidates.sort(key=lambda a:(a["policy_sha256"],a["success"],a["target"],a["rank_hash"]))
    ranks=Counter()
    for c in candidates:
        k=c["policy_sha256"],c["success"],c["target"]
        ranks[k]+=1
        c["within_stratum_rank"]=ranks[k]
    eligible=[c for c in candidates if not c["prior_observer"] and len(c["post_proxy_steps"])>=2]
    pairs=[]
    for a in [c for c in eligible if not c["success"]]:
        for b in [c for c in eligible if c["success"]]:
            if (a["target"],a["policy_sha256"])!=(b["target"],b["policy_sha256"]):
                continue
            pairs.append(dict(failure=a["uid"],success=b["uid"],scene_match=a["scene"]==b["scene"],
                              config_match=a["config_sha256"]==b["config_sha256"],attempt_match=a["stdout"]==b["stdout"],
                              initial_distance_difference_m=abs(a["initial_geodesic_m"]-b["initial_geodesic_m"]),
                              tie=[a["rank_hash"],b["rank_hash"]]))
    pairs.sort(key=lambda p:(not p["scene_match"],not p["config_match"],not p["attempt_match"],
                             p["initial_distance_difference_m"],p["tie"]))
    return dict(candidates=candidates,pairs=pairs,prior_trajectories=prior,
        input_sha256={str(p.relative_to(root)):checksum(p) for p in [cycles,masterfile,nativefile,rhofile,*windows]},
        script_sha256=checksum(Path(__file__)),
        scope="The ordered handoff is observed. Post-handoff proxy steps do not establish a spatial hit, "
              "a fresh supporting observation, eligibility or object identity. These pairs rank capture priority.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("prior_wave",type=Path)
    parser.add_argument("output",type=Path)
    a=parser.parse_args()
    result=screen(a.root.resolve(),a.prior_wave.resolve())
    with a.output.open("x",encoding="utf-8") as f:
        json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")
