"""Drive the registered fit and prospective scope without accessing held-out labels before lock."""
import argparse
import fcntl
import json
from pathlib import Path
import time

from instance_value_study import calibrate, evaluate, prospective
from linked_observation_table import run
from source_pair import digest,save


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("runs","out","helper"):
        ap.add_argument(key,type=Path)
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    mutex=(a.out/"run.lock").open("a")
    fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
    base=a.runs/"ch4_live_20261211_a"
    design=a.out/"registered_plan.json"
    specs={key:json.loads((base/key).read_text()) for key in ("instance_value_prereg01.json","instance_value_amendment01.json")}
    if not design.exists():save(design,specs)
    elif json.loads(design.read_text())!=specs:raise ValueError("Different preregistration")
    for suffix,cohort in (("f288","fit288"),("g60","fresh60")):
        dest=a.out/(cohort+"_observations.json")
        if not dest.exists():
            run(a.runs/("ch4_source_views_20261211_"+suffix),base/(cohort+"_complete_verifier.json"),a.helper,dest)
    model=a.out/"model.json"
    oof=a.out/"fit_oof.json"
    if not model.exists():calibrate(a.out/"fit288_observations.json",design,model,oof)
    if not oof.exists():raise ValueError("Model published with incomplete cross-fitting")
    if not (a.out/"dev60.json").exists():
        evaluate(a.out/"fresh60_observations.json",model,None,a.out/"dev60.json")
    print("MODEL",digest(model),flush=True)
    src=a.runs/"ch4_source_views_20261211_h407"
    release=a.runs/"ch4_h407_stay_only_20261212_a"
    while not (release/"identity.json").is_file() or not (src/"frozen_predictions_ready.json").is_file():
        time.sleep(15)
    source_verdicts=release/"stay_verdicts.json"
    manifest=json.loads((release/"identity.json").read_text())
    if digest(source_verdicts)!=manifest["source_view_file_sha256"] or manifest["source_protocol_sha256"]!=digest(src/"protocol.json"):
        raise ValueError("Unbound source verdicts")
    out_choice=a.out/"407_choices.json"
    if not out_choice.exists():prospective(src/"source_only_views.jsonl",source_verdicts,model,out_choice)
    lock=a.out/"407_locked.json"
    if not lock.exists():save(lock,dict(choices_sha=digest(out_choice),model_sha=digest(model),time_ns=time.time_ns()))
    locked=json.loads(lock.read_text())
    if (digest(out_choice),digest(model))!=(locked["choices_sha"],locked["model_sha"]):
        raise ValueError("The choices changed after lock")
    print("LOCKED",digest(out_choice),flush=True)
    original=base/"prospective40701/evaluation.json"
    # Completion of the primary study also certifies the raw verifier and endpoint hashes.
    while not original.is_file():time.sleep(15)
    measured=a.out/"407_observations.json"
    if not measured.exists():run(src,original,a.helper,measured)
    result=a.out/"407_measured_value.json"
    if not result.exists():evaluate(measured,model,out_choice,result)
    print("SCORED",digest(result),flush=True)
