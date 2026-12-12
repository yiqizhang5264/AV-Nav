"""At the first registered source only, replace the original action when a sealed STOP score passes."""
import argparse
from collections import Counter,defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys
from oracle_stop_at_observation import measure
from source_pair import ROOT,HIST,digest,save


def run(forecasts,out):
    out.mkdir(exist_ok=False,parents=True)
    seal=json.loads((forecasts/"prediction_seal.json").read_text())
    source=forecasts/"public_predictions.json"
    if digest(source)!=seal["forecasts"]:
        raise ValueError("Previously sealed predictions changed")
    save(out/"design.json",dict(code=digest(Path(__file__)),source=digest(source),weights=seal["weights"],
         policy="Only consider the original registered source step. If a frozen predicted probability passes its frozen 0.80 or 0.95 threshold, submit native Habitat STOP; otherwise retain original trajectory. Compare all six original unrefitted readouts and both thresholds, including eligible no-trigger cases. Repeat the source experiment separately in each historical cohort. The cohorts overlap; do not sum or treat as whole-population estimates."))
    sys.path[:0]=[str(ROOT/"checkout/beliefmapnav_failure_research/scripts"),*filter(None,json.loads(HIST.read_text())["paths"])]
    import habitat_sim as hs,probe_action_geometry as geo,probe_habitat_motion as motion
    from replay_full_opportunities import check_start
    from habitat.sims.habitat_simulator.habitat_simulator import HabitatSim
    from habitat.tasks.nav.nav import StopAction,DistanceToGoal,Success,SPL
    from habitat.core.embodied_task import Measurements
    mods=(hs,geo,motion,check_start,HabitatSim,StopAction,DistanceToGoal,Success,SPL,Measurements)
    panel=json.loads(source.read_text());ids={r["uid"] for r in panel}
    with (ROOT/"data/episode_master_index.csv").open(encoding="utf-8-sig",newline="") as f:
        master={r["episode_uid"]:r for r in csv.DictReader(f)}
    with gzip.open(ROOT/"diagnostics/module_events_02/timeline.jsonl.gz","rt") as f:
        seq={z["episode_uid"]:[s["action"] for s in z["rows"]] for z in map(json.loads,f) if z["episode_uid"] in ids}
    truth={(q["cohort"],q["uid"]):q for q in json.loads((forecasts/"native_truth.json").read_text())}
    keys=sorted(next(q["views"]["stay"]["forecast"] for q in panel if q.get("views",{}).get("stay",{}).get("forecast")))
    totals=defaultdict(Counter);results=[]
    for case in panel:
        uid=case["uid"];cohort=case["cohort"];t=case["source_t"]
        old=json.loads(master[uid]["metrics_json"])
        pred=case["views"].get("stay",{}).get("forecast") or {}
        stop=None
        if pred:
            calc=measure(master[uid],seq[uid],dict(source_t=t),None,mods)
            if not calc["original_registration"]:
                raise ValueError("Original trajectory failed registration: "+uid)
            stop=calc["stops"]["source_stop"]
            target=truth[(cohort,uid)]["views"]["stay"]
            if int(stop["success"])!=int(target["location"]) or abs(stop["distance_to_goal"]-target["dist"])>.01:
                raise ValueError("Independent source STOP differs: "+uid)
        for key in keys:
            for cutoff in (.8,.95):
                triggered=pred.get(key) is not None and pred[key]>=cutoff
                end=stop if triggered else old
                n=totals[f"{cohort}/{key}/{cutoff}"]
                n["registered"]+=1
                n["triggered"]+=int(triggered)
                n["original_success"]+=int(old["success"]);n["end_success"]+=int(end["success"])
                n["recovered"]+=int(end["success"]>old["success"])
                n["lost"]+=int(end["success"]<old["success"])
                n["delta_spl_sum"]+=end["spl"]-old["spl"]
                n["saved_actions"]+=len(seq[uid])-1-t if triggered else 0
        results.append(dict(uid=uid,cohort=cohort,t=t,original_sr=old["success"],original_spl=old["spl"],
                            forecast=pred,source_stop=stop))
    save(out/"rows.json",results)
    save(out/"summary.json",dict(registered=len(panel),distinct=len(ids),effects=totals))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("forecasts",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args();run(a.forecasts,a.out)
